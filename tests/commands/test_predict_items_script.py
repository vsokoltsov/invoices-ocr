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

all_log = os.getenv("STUB_ALL_LOG")
if all_log:
    with open(all_log, "a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "argv": sys.argv[1:],
            "uv_no_sync": os.getenv("UV_NO_SYNC", ""),
        }) + "\\n")
if "-c" in sys.argv:
    code = sys.argv[sys.argv.index("-c") + 1]
    if "ultra_infer" in code:
        sys.exit(1 if os.getenv("MISSING_HPI") else 0)
    print("check PaddleOCR")
    sys.exit(1 if os.getenv("MISSING_OCR_PACKAGES") else 0)
if sys.argv[1:2] == ["sync"]:
    print("uv sync " + " ".join(sys.argv[2:]))
    sys.exit(0)
if sys.argv[1:3] == ["pip", "install"]:
    print("uv pip install " + " ".join(sys.argv[3:]))
    sys.exit(0)
if "install_hpi_deps" in sys.argv:
    if os.getenv("FAIL_HPI_INSTALL"):
        print("HPI install failed")
        sys.exit(1)
    print("install hpi " + sys.argv[-1])
    sys.exit(0)
if "commands.cli" not in sys.argv:
    sys.exit(9)
args = sys.argv[sys.argv.index("commands.cli") + 1:]
def path(flag):
    return Path(args[args.index(flag) + 1])

if args[:3] == ["datasets", "download", "clearml"]:
    bundle = path("--destination-path")
    (bundle / "pdfs").mkdir(parents=True)
    (bundle / "pdfs" / "first.pdf").write_bytes(b"PDF")
    if not os.getenv("INCOMPLETE_BUNDLE"):
        (bundle / "raw.parquet").write_bytes(b"Parquet")
    print("dataset download " + args[args.index("--dataset-id") + 1])
elif args[:2] == ["datasets", "stage-pdfs"]:
    output_dir = path("--output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "val.pdf").write_bytes(b"PDF")
    print("stage pdfs")
elif args[:2] == ["models", "download-layoutlm"]:
    print("download " + args[2])
    if os.getenv("FAIL_DOWNLOAD") == args[2]:
        sys.exit(6)
elif args[:2] == ["models", "download-paddleocr"]:
    print("download paddleocr")
elif args[:2] == ["predict", "layoutlm"]:
    print("inference log")
    if os.getenv("FAIL_PREDICTION"):
        sys.exit(7)
    if "--output" in args:
        path("--output").write_text(json.dumps(args) + "\\n")
    else:
        output_dir = path("--output-dir")
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "args.json").write_text(json.dumps(args) + "\\n")
else:
    sys.exit(9)
"""


@pytest.fixture
def scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an isolated repository, model, and uv executable."""
    location = tmp_path / "infra/scripts/layoutlm"
    location.mkdir(parents=True)
    for name in ("predict.sh", "predict_items.sh"):
        shutil.copyfile(SCRIPTS / name, location / name)
    executable = tmp_path / "uv"
    executable.write_text(f"#!{sys.executable}\n{UV_STUB}")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    for option in (
        "DOCILE_TEST_DATASET_ID",
        "DOCILE_VAL_DATASET_ID",
        "DOCILE_VAL_DATA_DIR",
        "DOCILE_RAW",
        "DOWNLOAD_OCR_MODELS",
        "INSTALL_OCR_PACKAGES",
        "LAYOUTLM_ITEMS_ONLY",
        "LAYOUTLM_OUTPUT_SUFFIX",
        "INSTALL_LINUX_PACKAGES",
        "MODEL_DIR",
        "INFERENCE_MODEL_NAME",
        "INFERENCE_BODY_MODEL_NAME",
        "INFERENCE_ITEMS_MODEL_NAME",
        "INFERENCE_RENDER_DPI",
        "INFERENCE_PDF_TEXT_MODE",
        "INFERENCE_DIGITAL_RENDER_DPI",
        "INFERENCE_DIGITAL_MIN_WORDS",
        "PADDLEOCR_USE_TEXTLINE_ORIENTATION",
        "PADDLEOCR_DET_MODEL_NAME",
        "PADDLEOCR_REC_MODEL_NAME",
        "PADDLEOCR_REC_BATCH_SIZE",
        "PADDLEOCR_DET_LIMIT_SIDE_LEN",
        "PADDLEOCR_PRECISION",
        "PADDLEOCR_PROFILE",
        "PADDLEOCR_LANG",
        "PADDLEOCR_DEVICE",
        "PADDLEOCR_ENABLE_HPI",
        "INFERENCE_CACHE_DIR",
        "INFERENCE_MODELS_CACHE_DIR",
        "OUTPUT_PATH",
        "OUTPUT_DIR",
        "BENCHMARK_OUTPUT",
        "OCR_SOURCE",
        "TRACE_OUTPUT",
        "DEVICE",
        "UV_NO_SYNC",
        "STUB_ALL_LOG",
        "MISSING_OCR_PACKAGES",
        "MISSING_HPI",
        "FAIL_HPI_INSTALL",
        "INFERENCE_CACHE_IMAGES",
        "INFERENCE_WARMUP_OCR",
        "INFERENCE_USE_FP16",
    ):
        monkeypatch.delenv(option, raising=False)
    monkeypatch.setenv("DOCILE_TEST_DATA_DIR", str(tmp_path / "docile bundle"))
    (tmp_path / "May 1.final.pdf").write_bytes(b"PDF")
    return location


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Invoke Bash and keep stdout separate from diagnostic logs."""
    return subprocess.run(
        ["bash", str(script), *args], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    ("name", "output", "model"),
    [
        ("predict.sh", "May 1.final.json", None),
        ("predict_items.sh", "May 1.final_items.json", "layoutlmv3-items-best"),
    ],
)
def test_prediction_scripts_forward_options(
    scripts: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    output: str,
    model: str | None,
) -> None:
    script = scripts / name
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert all(len(line) <= 80 for line in script.read_text().splitlines())
    model_dir = tmp_path / "local model"
    (model_dir / "processor").mkdir(parents=True)
    (model_dir / "best.pt").touch()
    options = {
        "MODEL_DIR": (str(model_dir), "--checkpoint-dir"),
        "INFERENCE_RENDER_DPI": ("450", "--render-dpi"),
        "INFERENCE_PDF_TEXT_MODE": ("ocr_only", "--pdf-text-mode"),
        "INFERENCE_DIGITAL_RENDER_DPI": ("200", "--digital-render-dpi"),
        "INFERENCE_DIGITAL_MIN_WORDS": ("15", "--digital-min-words"),
        "PADDLEOCR_DET_MODEL_NAME": (
            "PP-OCRv5_mobile_det",
            "--ocr-det-model-name",
        ),
        "PADDLEOCR_REC_MODEL_NAME": (
            "PP-OCRv5_mobile_rec",
            "--ocr-rec-model-name",
        ),
        "PADDLEOCR_REC_BATCH_SIZE": ("48", "--ocr-rec-batch-size"),
        "PADDLEOCR_DET_LIMIT_SIDE_LEN": (
            "1280",
            "--ocr-det-limit-side-len",
        ),
        "PADDLEOCR_PRECISION": ("fp32", "--ocr-precision"),
        "INFERENCE_MODELS_CACHE_DIR": ("model cache", "--models-cache-dir"),
        "INFERENCE_CACHE_DIR": ("page cache", "--cache-dir"),
        "TRACE_OUTPUT": ("word trace.json", "--trace-output"),
    }
    monkeypatch.setenv("PADDLEOCR_USE_TEXTLINE_ORIENTATION", "false")
    monkeypatch.setenv("PADDLEOCR_ENABLE_HPI", "true")
    for env, (value, _) in options.items():
        monkeypatch.setenv(env, value)
    result = _run(script, "May 1.final.pdf")
    assert result.returncode == 0, result.stderr
    assert result.stdout == (tmp_path / output).read_text()
    assert "inference log" in result.stderr
    args = json.loads(result.stdout)
    assert args[:4] == ["predict", "layoutlm", "--pdf", "May 1.final.pdf"]
    for value, flag in options.values():
        assert args[args.index(flag) + 1] == value
    assert "--no-ocr-textline-orientation" in args
    assert "--ocr-enable-hpi" in args
    if model is not None:
        assert args[args.index("--model-name") + 1] == model
    else:
        assert "--model-name" not in args


_LEGACY_DOTENV = (
    "PADDLEOCR_PROFILE=mobile_fast\n"
    "PADDLEOCR_USE_TEXTLINE_ORIENTATION=true\n"
    "PADDLEOCR_DET_MODEL_NAME=\n"
    "PADDLEOCR_REC_MODEL_NAME=\n"
    "PADDLEOCR_ENABLE_HPI=false\n"
    "INFERENCE_RENDER_DPI=300\n"
)


def test_predict_script_reads_dotenv_profile_for_predict_and_download(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(_LEGACY_DOTENV, encoding="utf-8")
    log = tmp_path / "all.jsonl"
    monkeypatch.setenv("STUB_ALL_LOG", str(log))

    result = _run(scripts / "predict.sh", "May 1.final.pdf")

    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index("--ocr-profile") + 1] == "mobile_fast"
    for flag in (
        "--render-dpi",
        "--ocr-det-model-name",
        "--ocr-rec-model-name",
        "--ocr-textline-orientation",
        "--ocr-enable-hpi",
    ):
        assert flag not in args
    records = _all_records(log)
    download_record = next(
        record for record in records if "download-paddleocr" in record["argv"]
    )
    assert download_record["argv"][:3] == ["run", "--env-file", ".env"]
    download = download_record["argv"]
    assert download[download.index("--ocr-profile") + 1] == "mobile_fast"
    for flag in (
        "--ocr-det-model-name",
        "--ocr-rec-model-name",
        "--ocr-textline-orientation",
        "--ocr-enable-hpi",
    ):
        assert flag not in download


def test_predict_script_parses_exported_dotenv_profile(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(
        'export PADDLEOCR_PROFILE="mobile_fast" # selected profile\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("INSTALL_OCR_PACKAGES", "0")
    monkeypatch.setenv("DOWNLOAD_OCR_MODELS", "0")

    result = _run(scripts / "predict.sh", "May 1.final.pdf")

    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index("--ocr-profile") + 1] == "mobile_fast"


def test_predict_script_dotenv_fast_profile_enables_hpi_setup(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(_LEGACY_DOTENV, encoding="utf-8")
    _write_stub(
        tmp_path,
        "uname",
        'case "$1" in -m) echo x86_64 ;; *) echo Linux ;; esac',
    )
    log = tmp_path / "all.jsonl"
    monkeypatch.setenv("STUB_ALL_LOG", str(log))
    monkeypatch.setenv("INSTALL_LINUX_PACKAGES", "0")
    monkeypatch.setenv("PADDLEOCR_DEVICE", "cpu")
    monkeypatch.setenv("MISSING_HPI", "1")

    result = _run(scripts / "predict.sh", "May 1.final.pdf")

    assert result.returncode == 0, result.stderr
    argvs = [record["argv"] for record in _all_records(log)]
    assert ["run", "--no-sync", "paddleocr", "install_hpi_deps", "cpu"] in argvs
    download = next(argv for argv in argvs if "download-paddleocr" in argv)
    assert download[download.index("--ocr-profile") + 1] == "mobile_fast"


def test_predict_script_caller_env_overrides_mobile_profile(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PADDLEOCR_PROFILE", "mobile_fast")
    monkeypatch.setenv("INFERENCE_RENDER_DPI", "320")
    monkeypatch.setenv("PADDLEOCR_ENABLE_HPI", "false")
    monkeypatch.setenv("PADDLEOCR_USE_TEXTLINE_ORIENTATION", "true")
    monkeypatch.setenv("PADDLEOCR_DET_MODEL_NAME", "custom-det")
    monkeypatch.setenv("PADDLEOCR_REC_MODEL_NAME", "custom-rec")
    log = tmp_path / "all.jsonl"
    monkeypatch.setenv("STUB_ALL_LOG", str(log))

    result = _run(scripts / "predict.sh", "May 1.final.pdf")

    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index("--ocr-profile") + 1] == "mobile_fast"
    assert args[args.index("--render-dpi") + 1] == "320"
    assert "--ocr-textline-orientation" in args
    assert "--no-ocr-enable-hpi" in args
    assert args[args.index("--ocr-det-model-name") + 1] == "custom-det"
    assert args[args.index("--ocr-rec-model-name") + 1] == "custom-rec"
    argvs = [record["argv"] for record in _all_records(log)]
    download = next(argv for argv in argvs if "download-paddleocr" in argv)
    assert download[download.index("--ocr-profile") + 1] == "mobile_fast"
    assert "--ocr-textline-orientation" in download
    assert "--no-ocr-enable-hpi" in download
    assert download[download.index("--ocr-det-model-name") + 1] == "custom-det"
    assert download[download.index("--ocr-rec-model-name") + 1] == "custom-rec"


@pytest.mark.parametrize(
    ("install", "glib"),
    [("0", ""), ("1", "libglib2.0-0"), ("1", "libglib2.0-0t64")],
)
def test_predict_script_installs_linux_libraries_only_on_request(
    scripts: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    install: str,
    glib: str,
) -> None:
    commands = {
        "uname": "echo Linux",
        "sudo": 'exec "$@"',
        "apt-get": 'echo "apt-get $*"',
        "apt-cache": f"exit {int(glib != 'libglib2.0-0t64')}",
    }
    for name, command in commands.items():
        executable = tmp_path / name
        executable.write_text(f"#!/bin/sh\n{command}\n")
        executable.chmod(0o755)
    monkeypatch.setenv("INSTALL_LINUX_PACKAGES", install)

    result = _run(scripts / "predict.sh", "May 1.final.pdf")

    assert result.returncode == 0, result.stderr
    setup = (
        [
            "apt-get update",
            f"apt-get install -y --no-install-recommends libgl1 libgomp1 {glib}",
        ]
        if glib
        else []
    )
    assert result.stderr.splitlines() == [
        *setup,
        "download body",
        "download items",
        "check PaddleOCR",
        "download paddleocr",
        "inference log",
    ]
    assert json.loads(result.stdout)[:2] == ["predict", "layoutlm"]


def test_predict_script_skips_paddle_check_for_digital_only(
    scripts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INFERENCE_PDF_TEXT_MODE", "digital_only")
    result = _run(scripts / "predict.sh", "May 1.final.pdf")
    assert result.returncode == 0, result.stderr
    assert "check PaddleOCR" not in result.stderr
    args = json.loads(result.stdout)
    assert args[args.index("--pdf-text-mode") + 1] == "digital_only"


def test_predict_script_directory_batch_forwards_benchmark(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdfs = tmp_path / "pdfs dir"
    pdfs.mkdir()
    (pdfs / "first.pdf").write_bytes(b"PDF")
    monkeypatch.setenv("OUTPUT_DIR", "batch output")
    monkeypatch.setenv("BENCHMARK_OUTPUT", "batch timings.jsonl")
    result = _run(scripts / "predict.sh", "pdfs dir")
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    args = json.loads((tmp_path / "batch output" / "args.json").read_text())
    assert args[args.index("--pdf-dir") + 1] == "pdfs dir"
    assert args[args.index("--output-dir") + 1] == "batch output"
    assert args[args.index("--benchmark-output") + 1] == "batch timings.jsonl"
    assert "--full-invoice" in args


@pytest.mark.parametrize("input_kind", ["flag", "relative", "absolute"])
def test_predict_script_downloads_and_reuses_docile_benchmark_bundle(
    scripts: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    dataset_id = "171adfc338fc42b5bc89d03c5f2b1b1a"
    bundle = f"data/interim/docile-clearml/{dataset_id}"
    if input_kind == "flag":
        bundle = str(tmp_path / "docile bundle")
        source = "--docile-test"
    else:
        monkeypatch.delenv("DOCILE_TEST_DATA_DIR")
        source = f"./{bundle}/pdfs/"
        if input_kind == "absolute":
            source = str(tmp_path / bundle / "pdfs")
    monkeypatch.setenv("BENCHMARK_OUTPUT", "batch timings.jsonl")
    script = scripts / "predict.sh"

    first = _run(script, source)

    assert first.returncode == 0, first.stderr
    assert first.stderr.splitlines() == [
        f"dataset download {dataset_id}",
        "download body",
        "download items",
        "check PaddleOCR",
        "download paddleocr",
        "inference log",
    ]
    args = json.loads((tmp_path / "predictions/args.json").read_text())
    assert args[:4] == ["predict", "layoutlm", "--pdf-dir", f"{bundle}/pdfs"]
    assert args[args.index("--benchmark-output") + 1] == "batch timings.jsonl"
    assert "--docile-raw" not in args
    monkeypatch.setenv("BENCHMARK_OUTPUT", "second timings.jsonl")

    cached = _run(script, source)

    assert cached.returncode == 0, cached.stderr
    assert "dataset download" not in cached.stderr


def test_predict_script_does_not_download_for_missing_local_directory(
    scripts: Path,
) -> None:
    result = _run(scripts / "predict.sh", "local/missing/pdfs")

    assert result.returncode == 1
    assert "dataset download" not in result.stderr
    assert "Invoice PDF not found: local/missing/pdfs" in result.stderr


@pytest.mark.parametrize("document", ["first", "first.pdf"])
@pytest.mark.parametrize("ocr_source", ["pdf", "docile"])
def test_docile_download_and_dual_model_forwarding(
    scripts: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    document: str,
    ocr_source: str,
) -> None:
    monkeypatch.setenv("OCR_SOURCE", ocr_source)
    monkeypatch.setenv("INFERENCE_BODY_MODEL_NAME", "body")
    monkeypatch.setenv("INFERENCE_ITEMS_MODEL_NAME", "items")
    result = _run(scripts / "predict.sh", document)
    assert result.returncode == 0, result.stderr
    ocr_check = ["check PaddleOCR", "download paddleocr"] if ocr_source == "pdf" else []
    assert result.stderr.splitlines() == [
        "dataset download 171adfc338fc42b5bc89d03c5f2b1b1a",
        "download body",
        "download items",
        *ocr_check,
        "inference log",
    ]
    args = json.loads(result.stdout)
    assert "--full-invoice" in args
    bundle = tmp_path / "docile bundle"
    if ocr_source == "docile":
        assert args[args.index("--docile-raw") + 1] == str(bundle / "raw.parquet")
    else:
        assert "--docile-raw" not in args
    assert args[args.index("--pdf") + 1] == str(bundle / "pdfs/first.pdf")
    assert args[args.index("--body-model-name") + 1] == "body"
    assert args[args.index("--items-model-name") + 1] == "items"


def test_docile_bundle_is_reused_and_existing_pdf_takes_precedence(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCILE_TEST_DATASET_ID", "override")
    script = scripts / "predict.sh"
    first = _run(script, "first.pdf")
    assert first.returncode == 0, first.stderr
    assert "dataset download override" in first.stderr

    cached = _run(script, "first.pdf")
    assert cached.returncode == 0, cached.stderr
    assert "dataset download" not in cached.stderr
    assert cached.stdout == first.stdout

    (tmp_path / "first.pdf").write_bytes(b"local PDF")
    local = _run(script, "first.pdf")
    assert local.returncode == 0, local.stderr
    assert "dataset download" not in local.stderr
    assert json.loads(local.stdout)[:4] == ["predict", "layoutlm", "--pdf", "first.pdf"]


@pytest.mark.parametrize(
    ("document", "incomplete", "error"),
    [
        ("first.pdf", True, "Invalid DocILE bundle"),
        ("unknown.pdf", False, "Invoice PDF not found"),
        ("empty.pdf", False, "Invoice PDF is empty or not readable"),
    ],
)
def test_invalid_inputs_stop_prediction_after_downloads(
    scripts: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    document: str,
    incomplete: bool,
    error: str,
) -> None:
    (tmp_path / "empty.pdf").touch()
    if incomplete:
        monkeypatch.setenv("INCOMPLETE_BUNDLE", "1")
    result = _run(scripts / "predict.sh", document)
    assert result.returncode == 1
    assert result.stderr.splitlines()[-3:-1] == ["download body", "download items"]
    assert error in result.stderr.splitlines()[-1]
    assert not result.stdout


@pytest.mark.parametrize("role", ["body", "items"])
def test_failed_download_stops_prediction(
    scripts: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    monkeypatch.setenv("FAIL_DOWNLOAD", role)
    result = _run(scripts / "predict.sh", "May 1.final.pdf")
    assert result.returncode == 6
    assert "inference log" not in result.stderr
    assert not result.stdout


def test_failed_inference_does_not_print_stale_json(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = tmp_path / "May 1.final_items.json"
    stale.write_text("stale")
    monkeypatch.setenv("FAIL_PREDICTION", "1")
    result = _run(scripts / "predict_items.sh", "May 1.final.pdf")
    assert (result.returncode, result.stdout) == (7, "")
    assert stale.read_text() == "stale"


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


def test_predict_script_forwards_inference_runtime_flags(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INFERENCE_CACHE_IMAGES", "false")
    monkeypatch.setenv("INFERENCE_WARMUP_OCR", "true")
    monkeypatch.setenv("INFERENCE_USE_FP16", "false")
    result = _run(scripts / "predict.sh", "May 1.final.pdf")
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert "--no-cache-images" in args
    assert "--warmup-ocr" in args
    assert "--no-fp16" in args


def _write_stub(tmp_path: Path, name: str, body: str) -> None:
    """Install one shell command stub in tmp_path."""
    path = tmp_path / name
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


def _all_records(path: Path) -> list[dict]:
    """Read JSON records from the all-command stub log."""
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("present", [False, True])
def test_predict_script_auto_installs_missing_linux_libraries(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, present: bool
) -> None:
    _write_stub(tmp_path, "uname", "echo Linux")
    _write_stub(tmp_path, "sudo", 'exec "$@"')
    _write_stub(tmp_path, "apt-get", 'echo "apt-get $*"')
    _write_stub(tmp_path, "apt-cache", "exit 1")
    _write_stub(tmp_path, "dpkg", f"exit {int(not present)}")
    monkeypatch.delenv("INSTALL_LINUX_PACKAGES", raising=False)

    result = _run(scripts / "predict.sh", "May 1.final.pdf")

    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    expected = [
        "apt-get update",
        "apt-get install -y --no-install-recommends libgl1 libgomp1 libglib2.0-0",
    ]
    if present:
        assert "apt-get update" not in lines
    else:
        assert lines[:2] == expected


def test_predict_script_installs_gpu_ocr_hpi_and_downloads_weights(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_stub(
        tmp_path,
        "uname",
        'case "$1" in -m) echo x86_64 ;; *) echo Linux ;; esac',
    )
    log = tmp_path / "all.jsonl"
    monkeypatch.setenv("STUB_ALL_LOG", str(log))
    monkeypatch.setenv("INSTALL_LINUX_PACKAGES", "0")
    monkeypatch.setenv("MISSING_OCR_PACKAGES", "1")
    monkeypatch.setenv("PADDLEOCR_DEVICE", "cuda")
    monkeypatch.setenv("PADDLEOCR_PROFILE", "mobile_fast")
    monkeypatch.setenv("PADDLEOCR_ENABLE_HPI", "true")
    monkeypatch.setenv("MISSING_HPI", "1")

    result = _run(scripts / "predict.sh", "May 1.final.pdf")

    assert result.returncode == 0, result.stderr
    records = _all_records(log)
    argvs = [record["argv"] for record in records]
    assert ["sync", "--extra", "ocr-gpu"] in argvs
    assert ["pip", "install", "pip>=24.0"] in argvs
    assert [
        "run",
        "--no-sync",
        "paddleocr",
        "install_hpi_deps",
        "gpu",
    ] in argvs
    download = next(
        argv
        for argv in argvs
        if argv[:5] == ["run", "python", "-m", "commands.cli", "models"]
        and "download-paddleocr" in argv
    )
    assert download[download.index("--ocr-profile") + 1] == "mobile_fast"
    assert download[download.index("--ocr-device") + 1] == "cuda"
    predict = next(
        record
        for record in records
        if "predict" in record["argv"] and "layoutlm" in record["argv"]
    )
    assert predict["uv_no_sync"] == "1"


def test_predict_script_cpu_ocr_install_and_hpi_failure_warns(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_stub(
        tmp_path,
        "uname",
        'case "$1" in -m) echo x86_64 ;; *) echo Linux ;; esac',
    )
    log = tmp_path / "all.jsonl"
    monkeypatch.setenv("STUB_ALL_LOG", str(log))
    monkeypatch.setenv("INSTALL_LINUX_PACKAGES", "0")
    monkeypatch.setenv("MISSING_OCR_PACKAGES", "1")
    monkeypatch.setenv("PADDLEOCR_DEVICE", "cpu")
    monkeypatch.setenv("PADDLEOCR_ENABLE_HPI", "true")
    monkeypatch.setenv("MISSING_HPI", "1")
    monkeypatch.setenv("FAIL_HPI_INSTALL", "1")

    result = _run(scripts / "predict.sh", "May 1.final.pdf")

    assert result.returncode == 0, result.stderr
    argvs = [record["argv"] for record in _all_records(log)]
    assert ["sync"] in argvs
    assert ["sync", "--extra", "ocr-gpu"] not in argvs
    assert [
        "pip",
        "install",
        "paddlepaddle>=3.0.0",
        "paddleocr>=2.9.1",
    ] in argvs
    assert ["pip", "install", "pip>=24.0"] in argvs
    assert [
        "run",
        "--no-sync",
        "paddleocr",
        "install_hpi_deps",
        "cpu",
    ] in argvs
    assert "Warning: PaddleX HPI dependencies are unavailable." in result.stderr
    assert "inference log" in result.stderr


def test_predict_script_missing_ocr_fails_only_when_install_disabled(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "all.jsonl"
    monkeypatch.setenv("STUB_ALL_LOG", str(log))
    monkeypatch.setenv("MISSING_OCR_PACKAGES", "1")
    monkeypatch.setenv("INSTALL_OCR_PACKAGES", "0")

    result = _run(scripts / "predict.sh", "May 1.final.pdf")

    assert result.returncode == 1
    assert "Install PaddleOCR" in result.stderr
    assert "inference log" not in result.stderr
    assert not any(record["argv"][:1] == ["sync"] for record in _all_records(log))


def test_predict_script_can_skip_ocr_model_weight_download(
    scripts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOWNLOAD_OCR_MODELS", "0")
    result = _run(scripts / "predict.sh", "May 1.final.pdf")
    assert result.returncode == 0, result.stderr
    assert "download paddleocr" not in result.stderr
    assert "check PaddleOCR" in result.stderr


def test_predict_script_downloads_and_stages_docile_validation_bundle(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    val_id = "1b154ac732494dd580f0b3544b7ea5aa"
    val_dir = tmp_path / "val bundle"
    monkeypatch.setenv("DOCILE_VAL_DATA_DIR", str(val_dir))
    monkeypatch.setenv("BENCHMARK_OUTPUT", "batch timings.jsonl")
    script = scripts / "predict.sh"

    first = _run(script, "--docile-val")

    assert first.returncode == 0, first.stderr
    lines = first.stderr.splitlines()
    assert f"dataset download {val_id}" in lines
    assert "stage pdfs" in lines
    assert "download body" in lines
    assert "download items" in lines
    assert "check PaddleOCR" in lines
    assert "download paddleocr" in lines
    args = json.loads((tmp_path / "predictions/args.json").read_text())
    assert args[args.index("--pdf-dir") + 1] == str(val_dir / "val_pdfs")

    second = _run(script, "--docile-val")
    assert second.returncode == 0, second.stderr
    assert "dataset download" not in second.stderr


def test_predict_items_script_downloads_custom_items_checkpoint(
    scripts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "all.jsonl"
    monkeypatch.setenv("STUB_ALL_LOG", str(log))
    monkeypatch.setenv("INFERENCE_MODEL_NAME", "custom-items")

    result = _run(scripts / "predict_items.sh", "May 1.final.pdf")

    assert result.returncode == 0, result.stderr
    argvs = [record["argv"] for record in _all_records(log)]
    download = next(
        argv
        for argv in argvs
        if argv[:5] == ["run", "python", "-m", "commands.cli", "models"]
        and "download-layoutlm" in argv
    )
    assert download[download.index("--model-name") + 1] == "custom-items"
    assert download[download.index("download-layoutlm") + 1] == "items"
    assert not any("download-layoutlm" in argv and "body" in argv for argv in argvs)
