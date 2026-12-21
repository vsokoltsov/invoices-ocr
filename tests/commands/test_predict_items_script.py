"""Verify the shell entry point with a local command stub."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "infra/scripts/layoutlm"
UV_STUB = """
import json
import os
import sys
from pathlib import Path

args = sys.argv[sys.argv.index("commands.cli") + 1:]
def path(flag):
    return Path(args[args.index(flag) + 1])

if args[:2] == ["models", "download"]:
    model = path("--destination-path")
    (model / "best.pt").touch()
    (model / "processor").mkdir()
    (model / "model-id").write_text("downloaded")
    print("model download")
elif args[:2] == ["predict", "layoutlm-items"]:
    print("inference log")
    if os.getenv("FAIL_PREDICTION"):
        sys.exit(7)
    path("--output").write_text(json.dumps(args) + "\\n")
else:
    sys.exit(9)
"""


@pytest.fixture
def script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an isolated repository, bundle, model and uv executable."""
    location = tmp_path / "infra/scripts/layoutlm"
    location.mkdir(parents=True)
    script = location / "predict_items.sh"
    shutil.copyfile(SCRIPTS / script.name, script)
    executable = tmp_path / "uv"
    executable.write_text(f"#!{sys.executable}\n{UV_STUB}")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    for option in ("MODEL_NAME", "OUTPUT_PATH", "OCR_SOURCE", "TRACE_OUTPUT", "DEVICE"):
        monkeypatch.delenv(option, raising=False)
    bundle = tmp_path / "docile bundle"
    (bundle / "pdfs").mkdir(parents=True)
    (bundle / "raw.parquet").touch()
    for document_id in ("first", "second"):
        (bundle / "pdfs" / f"{document_id}.pdf").touch()
    model = tmp_path / "local model"
    model.mkdir()
    (model / "best.pt").touch()
    (model / "processor").mkdir()
    (model / "split_manifest.csv").write_text(
        "document_id,split,accepted\nignored,train,true\nfirst,test,True\n"
    )
    (tmp_path / "invoices").mkdir()
    (tmp_path / "invoices/May 1.final.pdf").touch()
    monkeypatch.setenv("MODEL_DIR", str(model))
    monkeypatch.setenv("DOCILE_TEST_DATA_DIR", str(bundle))
    return script


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Invoke Bash and keep stdout separate from diagnostic logs."""
    return subprocess.run(
        ["bash", str(script), *args], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    ("arguments", "output"),
    [
        ((), "first_items.json"),
        (("first",), "first_items.json"),
        (("invoices/May 1.final.pdf",), "May 1.final_items.json"),
    ],
)
def test_default_output_matches_stdout(
    script: Path, tmp_path: Path, arguments: tuple[str, ...], output: str
) -> None:
    result = _run(script, *arguments)
    assert result.returncode == 0, result.stderr
    assert result.stdout == (tmp_path / output).read_text()
    assert "--docile-raw" not in json.loads(result.stdout)
    assert "inference log" in result.stderr
    assert "model download" not in result.stderr


def test_docile_outputs_and_override(
    script: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OCR_SOURCE", "docile")
    monkeypatch.setenv("TRACE_OUTPUT", "traces/word trace.json")
    (tmp_path / "items.json").write_text("legacy")
    for document_id, arguments in (("first", ()), ("second", ("second",))):
        result = _run(script, *arguments)
        assert result.returncode == 0, result.stderr
        assert result.stdout == (tmp_path / f"{document_id}_items.json").read_text()
        args = json.loads(result.stdout)
        assert args[args.index("--docile-raw") + 1] == str(
            tmp_path / "docile bundle/raw.parquet"
        )
        assert args[args.index("--trace-output") + 1] == "traces/word trace.json"
    monkeypatch.setenv("OUTPUT_PATH", "chosen output.json")
    result = _run(script, "first")
    assert result.returncode == 0, result.stderr
    assert result.stdout == (tmp_path / "chosen output.json").read_text()
    assert (tmp_path / "items.json").read_text() == "legacy"
    assert (tmp_path / "first_items.json").is_file()
    assert (tmp_path / "second_items.json").is_file()
    assert (tmp_path / "local model/best.pt").is_file()


def test_failed_inference_does_not_print_stale_json(
    script: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = tmp_path / "first_items.json"
    stale.write_text("stale")
    monkeypatch.setenv("FAIL_PREDICTION", "1")
    result = _run(script, "first")
    assert (result.returncode, result.stdout) == (7, "")
    assert stale.read_text() == "stale"
    assert (tmp_path / "local model/best.pt").is_file()


def test_download_model_uses_temporary_directory(
    script: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MODEL_DIR")
    result = _run(script, "first", "published-model")
    assert result.returncode == 0, result.stderr
    assert result.stdout == (tmp_path / "first_items.json").read_text()
    args = json.loads(result.stdout)
    assert args[args.index("--model-id") + 1] == "downloaded"
    assert not Path(args[args.index("--checkpoint") + 1]).parent.exists()
    assert "model download" in result.stderr


@pytest.mark.parametrize(
    ("options", "arguments", "error"),
    [
        ({}, ("first", "named"), "explicit model name"),
        ({"OCR_SOURCE": "bad"}, ("first",), "must be pdf or docile"),
        ({"OCR_SOURCE": "docile"}, ("invoices/May 1.final.pdf",), "document ID"),
    ],
)
def test_invalid_options(
    script: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, str],
    arguments: tuple[str, ...],
    error: str,
) -> None:
    for name, value in options.items():
        monkeypatch.setenv(name, value)
    result = _run(script, *arguments)
    assert result.returncode != 0
    assert result.stdout == ""
    assert error in result.stderr


def test_missing_processor(script: Path, tmp_path: Path) -> None:
    (tmp_path / "local model/processor").rmdir()
    result = _run(script, "first")
    assert result.returncode != 0
    assert result.stdout == ""
    assert "requires best.pt and processor/" in result.stderr


@pytest.mark.parametrize("name", ["train", "evaluate"])
def test_train_and_evaluate_script_options(name: str) -> None:
    script = (SCRIPTS / f"{name}_items.sh").read_text()
    options = {
        line.split(maxsplit=1)[0]
        for line in script.splitlines()
        if line.lstrip().startswith("--")
    }
    for option in (
        "--diagnostic-dir",
        "--model-debug-dir",
        "--max-visualizations",
        "--captum-steps",
    ):
        assert option in options
    if name == "train":
        assert "--validation-only" in options
        assert "--calibrate-validation" in options
        assert "--save-last-checkpoint" in options
        assert "--save-epoch-checkpoints" in options
    else:
        assert "--calibrate-validation" not in options
        assert 'CALIBRATE_VALIDATION="${CALIBRATE_VALIDATION:-0}"' in script
        assert "CALIBRATION_ARGS=(--calibrate-validation)" in script
        assert '${CALIBRATION_ARGS[@]+"${CALIBRATION_ARGS[@]}"}' in script
        assert "commands.cli evaluate layoutlm" in script
        assert '--checkpoint-path "${CHECKPOINT_PATH}"' in script


@pytest.mark.parametrize(
    ("name", "variable", "flag"),
    [
        ("evaluate", "CALIBRATE_VALIDATION", "--calibrate-validation"),
        ("evaluate", "VALIDATION_ONLY", "--validation-only"),
        ("train", "RECOVER_PARTIAL_TRAIN", "--recover-partial-train"),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_item_script_optional_arguments(
    name: str,
    variable: str,
    flag: str,
    enabled: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = tmp_path / "uv"
    executable.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("PUBLISH_CLEARML", "0")
    monkeypatch.setenv("EXECUTION_MODE", "direct")
    if name == "evaluate":
        prepared = tmp_path / "prepared.parquet"
        prepared.touch()
        monkeypatch.setenv("DATASET_PATH", str(prepared))
        checkpoint = tmp_path / "epoch_08.pt"
        checkpoint.touch()
        monkeypatch.setenv("CHECKPOINT_PATH", str(checkpoint))
    monkeypatch.delenv(variable, raising=False)
    if enabled:
        monkeypatch.setenv(variable, "1")
    result = subprocess.run(
        ["bash", str(SCRIPTS / f"{name}_items.sh")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    command = "preprocess" if name == "train" else "evaluate"
    args = next(
        args
        for line in result.stdout.splitlines()
        if command in (args := json.loads(line))
    )
    assert (flag in args) == enabled


@pytest.mark.parametrize("background_weight", [None, "0.75"])
def test_train_items_uses_v5_validation_gate_and_optional_background_weight(
    background_weight: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = tmp_path / "uv"
    executable.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("EXECUTION_MODE", "direct")
    monkeypatch.delenv("RUN_NAME", raising=False)
    monkeypatch.delenv("PREPROCESSED_PARQUET", raising=False)
    monkeypatch.delenv("BACKGROUND_WEIGHT", raising=False)
    monkeypatch.delenv("RECOVER_PARTIAL_TRAIN", raising=False)
    if background_weight is not None:
        monkeypatch.setenv("BACKGROUND_WEIGHT", background_weight)
    result = subprocess.run(
        ["bash", str(SCRIPTS / "train_items.sh")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    args = next(
        args
        for line in result.stdout.splitlines()
        if "train" in (args := json.loads(line))
    )
    assert "--validation-only" in args
    assert args[args.index("--output-dir") + 1].startswith("./runs/layoutlm_items_v5_")
    assert args[args.index("--dataset-path") + 1].endswith(
        "docile-layoutlm-items-v4.parquet"
    )
    if background_weight is None:
        assert "--background-weight" not in args
    else:
        assert args[args.index("--background-weight") + 1] == background_weight


@pytest.mark.parametrize(
    ("name", "options", "prepared", "error"),
    [
        (
            "train",
            {"EXECUTION_MODE": "pipeline"},
            False,
            "requires EXECUTION_MODE=direct",
        ),
        (
            "evaluate",
            {"PUBLISH_CLEARML": "0"},
            False,
            "requires an existing prepared Parquet",
        ),
        ("evaluate", {"PUBLISH_CLEARML": "0"}, True, "requires a saved checkpoint"),
        (
            "evaluate",
            {"PUBLISH_CLEARML": "1"},
            False,
            "cannot be combined with PUBLISH_CLEARML=1",
        ),
    ],
)
def test_item_scripts_stop_before_downloads_when_validation_gate_is_invalid(
    name: str,
    options: dict[str, str],
    prepared: bool,
    error: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VALIDATION_ONLY", "1")
    dataset_path = tmp_path / "prepared.parquet"
    if prepared:
        dataset_path.touch()
    monkeypatch.setenv("DATASET_PATH", str(dataset_path))
    monkeypatch.setenv("CHECKPOINT_PATH", str(tmp_path / "missing.pt"))
    for key, value in options.items():
        monkeypatch.setenv(key, value)
    result = subprocess.run(
        ["bash", str(SCRIPTS / f"{name}_items.sh")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert error in result.stderr
    assert list(tmp_path.iterdir()) == ([dataset_path] if prepared else [])


@pytest.mark.parametrize(
    ("script_name", "expected_model", "expected_xy_cut"),
    [
        ("evaluate_body.sh", "layoutlmv3-body-best", "--xy-cut"),
        ("evaluate_items.sh", "layoutlmv3-items-best", "--no-xy-cut"),
    ],
)
@pytest.mark.parametrize("preloaded", [False, True])
def test_evaluate_scripts_download_missing_clearml_inputs(
    script_name: str,
    expected_model: str,
    expected_xy_cut: str,
    preloaded: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = tmp_path / "uv"
    executable.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    checkpoint = tmp_path / "model/best.pt"
    dataset = tmp_path / "prepared.parquet"
    images_dir = tmp_path / "images-bundle/images"
    if preloaded:
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        dataset.touch()
        (images_dir / "dpi_150").mkdir(parents=True)
    monkeypatch.setenv("CHECKPOINT_PATH", str(checkpoint))
    monkeypatch.setenv("DATASET_PATH", str(dataset))
    monkeypatch.setenv("IMAGES_BUNDLE_DIR", str(images_dir.parent))
    monkeypatch.setenv("IMAGES_PATH", str(images_dir))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "eval/output"))
    result = subprocess.run(
        ["bash", str(SCRIPTS / script_name)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in result.stdout.splitlines()]
    subcommands = [
        args[args.index("commands.cli") + 1 : args.index("commands.cli") + 3]
        for args in calls
    ]
    if preloaded:
        assert subcommands == [["evaluate", "layoutlm"]]
    else:
        assert subcommands == [
            ["models", "download"],
            ["datasets", "download"],
            ["preprocess", "layoutlm"],
            ["datasets", "download"],
            ["evaluate", "layoutlm"],
        ]
        assert expected_model in calls[0]
        assert expected_xy_cut in calls[2]
