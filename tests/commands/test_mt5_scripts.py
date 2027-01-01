import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "infra/scripts/mt5"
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
    os.execv(sys.executable, [sys.executable, *sys.argv[sys.argv.index("python") + 1:]])
args = sys.argv[sys.argv.index("commands.cli") + 1:]
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps(args) + "\\n")
if args[:3] == ["datasets", "download", "clearml"]:
    destination = Path(args[args.index("--destination-path") + 1])
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "pdfs").mkdir(parents=True, exist_ok=True)
    (destination / "pdfs" / "first.pdf").write_bytes(b"PDF")
    if not os.getenv("OMIT_RAW_PARQUET"):
        (destination / "raw.parquet").write_text("raw")
elif args[:2] == ["datasets", "stage-pdfs"]:
    output = Path(args[args.index("--output-dir") + 1])
    output.mkdir(parents=True, exist_ok=True)
    (output / "val.pdf").write_bytes(b"PDF")
    print("stage pdfs")
elif args[:2] == ["preprocess", "mt5"]:
    source = Path(args[args.index("--source-path") + 1])
    assert source.is_file()
    output = Path(args[args.index("--output-path") + 1])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("prepared")
elif args[:2] == ["models", "download-mt5"]:
    print("download mt5")
elif args[:2] == ["models", "download-paddleocr"]:
    print("download paddleocr")
elif args[:2] == ["predict", "mt5"]:
    print(json.dumps(args))
"""


@pytest.fixture
def stub_uv(tmp_path, monkeypatch):
    executable = tmp_path / "uv"
    executable.write_text(f"#!{sys.executable}\n{UV_STUB}")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    log = tmp_path / "args.jsonl"
    monkeypatch.setenv("STUB_LOG", str(log))
    return log


def _run(script: str, *args: str, cwd: Path, env: dict | None = None):
    return subprocess.run(
        ["bash", str(SCRIPTS / script), *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=cwd,
        env={**os.environ, **(env or {})},
    )


def _logged(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_scripts_syntax_length_and_executable_bits():
    for name in ("train_body.sh", "evaluate_body.sh", "predict.sh"):
        path = SCRIPTS / name
        subprocess.run(["bash", "-n", str(path)], check=True)
        assert os.access(path, os.X_OK)
        assert all(len(line) <= 80 for line in path.read_text().splitlines())


@pytest.mark.parametrize(
    "override_schedule", [False, True], ids=["default-schedule", "override-schedule"]
)
def test_train_body_forwards_preprocess_and_validation_only(
    tmp_path: Path,
    stub_uv: Path,
    monkeypatch: pytest.MonkeyPatch,
    override_schedule: bool,
) -> None:
    monkeypatch.delenv("VAL_GENERATION_START_EPOCH", raising=False)
    monkeypatch.delenv("VAL_GENERATION_INTERVAL", raising=False)
    if override_schedule:
        monkeypatch.setenv("VAL_GENERATION_START_EPOCH", "4")
        monkeypatch.setenv("VAL_GENERATION_INTERVAL", "2")
    run_dir = tmp_path / "run"
    dataset = tmp_path / "data" / "docile-mt5.parquet"
    raw = tmp_path / "raw.parquet"
    raw.write_text("raw")
    result = _run(
        "train_body.sh",
        cwd=tmp_path,
        env={
            "RAW_PARQUET": str(raw),
            "DATASET_PATH": str(dataset),
            "RUN_DIR": str(run_dir),
            "VALIDATION_ONLY": "1",
            "SPATIAL_MODE": "line_yx",
            "MULTI_PAGE_MODE": "page_chunk",
            "PRECISION": "fp32",
            "DEVICE": "cpu",
            "NUM_BEAMS": "2",
            "CONSTRAIN_DECODING": "true",
            "MAX_SOURCE_LENGTH": "2048",
            "MAX_TARGET_LENGTH": "128",
            "LEARNING_RATE": "2e-4",
            "EVAL_BATCH_SIZE": "16",
            "DATALOADER_NUM_WORKERS": "1",
        },
    )
    assert result.returncode == 0, result.stderr
    preprocess, train = _logged(stub_uv)
    assert preprocess[:2] == ["preprocess", "mt5"]
    assert preprocess[preprocess.index("--source-path") + 1] == str(raw)
    assert preprocess[preprocess.index("--output-path") + 1] == str(dataset)
    assert "--use-snapped-boxes" in preprocess
    assert "--xy-cut" in preprocess
    assert train[:2] == ["train", "mt5"]
    assert "--validation-only" in train
    assert train[train.index("--dataset-path") + 1] == str(dataset)
    assert train[train.index("--output-dir") + 1] == str(run_dir / "output")
    assert train[train.index("--checkpoint-path") + 1] == str(
        run_dir / "output" / "best.pt"
    )
    assert train[train.index("--diagnostic-dir") + 1] == str(run_dir / "diagnostics")
    assert train[train.index("--spatial-mode") + 1] == "line_yx"
    assert train[train.index("--multi-page-mode") + 1] == "page_chunk"
    assert train[train.index("--precision") + 1] == "fp32"
    assert train[train.index("--device") + 1] == "cpu"
    assert train[train.index("--num-beams") + 1] == "2"
    assert "--constrain-decoding" in train
    assert train[train.index("--max-source-length") + 1] == "2048"
    assert train[train.index("--max-target-length") + 1] == "128"
    for flag, value in {
        "--learning-rate": "2e-4",
        "--eval-batch-size": "16",
        "--dataloader-num-workers": "1",
        "--val-generation-start-epoch": "4" if override_schedule else "1",
        "--val-generation-interval": "2" if override_schedule else "1",
    }.items():
        assert train[train.index(flag) + 1] == value


@pytest.mark.parametrize("dataset_id", ["", "custom-id"])
def test_train_body_downloads_missing_raw_bundle(
    tmp_path: Path, stub_uv: Path, dataset_id: str
) -> None:
    raw_dir = tmp_path / "docile bundle"
    result = _run(
        "train_body.sh",
        cwd=tmp_path,
        env={
            "RAW_DIR": str(raw_dir),
            "RAW_PARQUET": "",
            "DATASET_PATH": str(tmp_path / "prepared.parquet"),
            "RUN_DIR": str(tmp_path / "run"),
            "CLEARML_DATASET_ID": dataset_id,
            "EXECUTION_MODE": "direct",
            "VALIDATION_ONLY": "1",
        },
    )
    assert result.returncode == 0, result.stderr
    download, preprocess, train = _logged(stub_uv)
    assert download == [
        "datasets",
        "download",
        "clearml",
        "--dataset-id",
        dataset_id or "1b154ac732494dd580f0b3544b7ea5aa",
        "--destination-path",
        str(raw_dir),
    ]
    assert preprocess[:2] == ["preprocess", "mt5"]
    assert preprocess[preprocess.index("--source-path") + 1] == str(
        raw_dir / "raw.parquet"
    )
    assert train[:2] == ["train", "mt5"]
    assert "--validation-only" in train


def test_train_body_stops_when_download_has_no_raw_parquet(
    tmp_path: Path, stub_uv: Path
) -> None:
    result = _run(
        "train_body.sh",
        cwd=tmp_path,
        env={
            "RAW_DIR": str(tmp_path / "bundle"),
            "RAW_PARQUET": "",
            "DATASET_PATH": str(tmp_path / "prepared.parquet"),
            "RUN_DIR": str(tmp_path / "run"),
            "OMIT_RAW_PARQUET": "1",
        },
    )
    assert result.returncode == 1
    assert "Raw DocILE Parquet not found:" in result.stderr
    (download,) = _logged(stub_uv)
    assert download[:3] == ["datasets", "download", "clearml"]


@pytest.mark.parametrize(("version", "force"), [(1, "0"), (2, "0"), (2, "1")])
def test_train_body_reuses_only_current_cache_without_force(
    tmp_path, stub_uv, version, force
):
    run_dir = tmp_path / "run"
    dataset = tmp_path / "existing.parquet"
    raw = tmp_path / "raw.parquet"
    raw.touch()
    payload = json.dumps(
        {
            "configuration": {
                "version": version,
                "model": "mt5",
                "word_assignment": "grouped",
            }
        }
    )
    pq.write_table(pa.table({"prepared_records": [payload]}), dataset)
    result = _run(
        "train_body.sh",
        cwd=tmp_path,
        env={
            "DATASET_PATH": str(dataset),
            "RUN_DIR": str(run_dir),
            "RAW_PARQUET": str(raw),
            "FORCE_PREPROCESS": force,
            "EXECUTION_MODE": "pipeline",
            "VALIDATION_ONLY": "0",
            "CLEARML_PROJECT": "ocr-test",
            "CLEARML_EXECUTION": "agent",
            "CLEARML_QUEUE": "gpu",
            "CONSTRAIN_DECODING": "false",
        },
    )
    assert result.returncode == 0, result.stderr
    *preprocess, command = _logged(stub_uv)
    assert [args[:2] for args in preprocess] == (
        [["preprocess", "mt5"]] if version == 1 or force == "1" else []
    )
    assert command[:2] == ["pipeline", "mt5"]
    assert command[command.index("--project") + 1] == "ocr-test"
    assert command[command.index("--execution") + 1] == "agent"
    assert command[command.index("--queue") + 1] == "gpu"
    assert "--validation-only" not in command
    assert "--no-constrain-decoding" in command


def test_pipeline_script_rejects_validation_only_before_loading_data(tmp_path, stub_uv):
    result = _run(
        "train_body.sh",
        cwd=tmp_path,
        env={"EXECUTION_MODE": "pipeline", "VALIDATION_ONLY": "1"},
    )
    assert result.returncode == 1
    assert "Use EXECUTION_MODE=direct for VALIDATION_ONLY=1." in result.stderr
    assert not stub_uv.exists()


def test_evaluate_script_stops_when_local_checkpoint_is_missing(tmp_path, stub_uv):
    result = _run(
        "evaluate_body.sh",
        cwd=tmp_path,
        env={"CHECKPOINT_PATH": str(tmp_path / "missing.pt")},
    )
    assert result.returncode == 1
    assert "mT5 checkpoint not found:" in result.stderr
    assert not stub_uv.exists()


@pytest.mark.parametrize(
    ("validation_only", "publish", "extra_flags"),
    [
        ("0", "1", ["--publish-clearml"]),
        ("1", "0", ["--validation-only"]),
    ],
)
def test_evaluate_body_forwards_options(
    tmp_path, stub_uv, validation_only, publish, extra_flags
):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_text("weights")
    dataset = tmp_path / "data.parquet"
    dataset.write_text("prepared")
    output = tmp_path / "out"
    diagnostics = tmp_path / "diag"
    result = _run(
        "evaluate_body.sh",
        cwd=tmp_path,
        env={
            "CHECKPOINT_PATH": str(checkpoint),
            "DATASET_PATH": str(dataset),
            "OUTPUT_DIR": str(output),
            "DIAGNOSTIC_DIR": str(diagnostics),
            "VALIDATION_ONLY": validation_only,
            "PUBLISH_CLEARML": publish,
            "DEVICE": "cpu",
            "PRECISION": "fp32",
            "EVAL_BATCH_SIZE": "8",
            "COMPARE_VALIDATION": str(tmp_path / "baseline")
            if validation_only == "1"
            else "",
            "COMPARISON_OUTPUT": str(tmp_path / "compare.json")
            if validation_only == "1"
            else "",
            "NUM_BEAMS": "2",
            "CONSTRAIN_DECODING": "true",
        },
    )
    assert result.returncode == 0, result.stderr
    (command,) = _logged(stub_uv)
    assert command[:2] == ["evaluate", "mt5"]
    assert command[command.index("--checkpoint-path") + 1] == str(checkpoint)
    assert command[command.index("--dataset-path") + 1] == str(dataset)
    assert command[command.index("--output-dir") + 1] == str(output)
    assert command[command.index("--diagnostic-dir") + 1] == str(diagnostics)
    assert command[command.index("--device") + 1] == "cpu"
    assert command[command.index("--precision") + 1] == "fp32"
    assert command[command.index("--eval-batch-size") + 1] == "8"
    if validation_only == "1":
        assert command[command.index("--compare-validation") + 1] == str(
            tmp_path / "baseline"
        )
        assert command[command.index("--comparison-output") + 1] == str(
            tmp_path / "compare.json"
        )
    assert command[command.index("--num-beams") + 1] == "2"
    assert "--constrain-decoding" in command
    for flag in extra_flags:
        assert flag in command


def test_predict_script_forwards_single_pdf_options(tmp_path, stub_uv):
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")
    raw = tmp_path / "raw.parquet"
    raw.write_text("raw")
    model_dir = tmp_path / "model"
    output = tmp_path / "result.json"
    trace = tmp_path / "trace.json"
    benchmark = tmp_path / "timings.jsonl"
    result = _run(
        "predict.sh",
        str(pdf),
        cwd=tmp_path,
        env={
            "MODEL_NAME": "mt5-custom",
            "MODEL_DIR": str(model_dir),
            "OUTPUT": str(output),
            "TRACE_OUTPUT": str(trace),
            "BENCHMARK_OUTPUT": str(benchmark),
            "DOCILE_RAW": str(raw),
            "NUM_BEAMS": "2",
            "CONSTRAIN_DECODING": "true",
            "CACHE_IMAGES": "false",
            "WARMUP_OCR": "true",
            "DEVICE": "cpu",
            "INFERENCE_PDF_TEXT_MODE": "digital_only",
            "INFERENCE_DIGITAL_RENDER_DPI": "200",
            "INFERENCE_DIGITAL_MIN_WORDS": "15",
            "PADDLEOCR_USE_TEXTLINE_ORIENTATION": "false",
            "PADDLEOCR_DET_MODEL_NAME": "PP-OCRv5_mobile_det",
            "PADDLEOCR_REC_MODEL_NAME": "PP-OCRv5_mobile_rec",
            "PADDLEOCR_REC_BATCH_SIZE": "48",
            "PADDLEOCR_DET_LIMIT_SIDE_LEN": "1280",
            "PADDLEOCR_PRECISION": "fp32",
            "PADDLEOCR_ENABLE_HPI": "true",
            "REFRESH_MODEL": "1",
            "REFRESH_OCR": "1",
        },
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[:3] == ["predict", "mt5", "--pdf"]
    assert args[args.index("--pdf") + 1] == str(pdf)
    assert args[args.index("--model-name") + 1] == "mt5-custom"
    assert args[args.index("--checkpoint-dir") + 1] == str(model_dir)
    assert args[args.index("--output") + 1] == str(output)
    assert args[args.index("--trace-output") + 1] == str(trace)
    assert args[args.index("--benchmark-output") + 1] == str(benchmark)
    assert args[args.index("--docile-raw") + 1] == str(raw)
    assert args[args.index("--num-beams") + 1] == "2"
    assert "--constrain-decoding" in args
    assert "--no-cache-images" in args
    assert "--warmup-ocr" in args
    assert args[args.index("--device") + 1] == "cpu"
    assert args[args.index("--pdf-text-mode") + 1] == "digital_only"
    assert args[args.index("--digital-render-dpi") + 1] == "200"
    assert args[args.index("--digital-min-words") + 1] == "15"
    assert "--no-ocr-textline-orientation" in args
    assert args[args.index("--ocr-det-model-name") + 1] == "PP-OCRv5_mobile_det"
    assert args[args.index("--ocr-rec-model-name") + 1] == "PP-OCRv5_mobile_rec"
    assert args[args.index("--ocr-rec-batch-size") + 1] == "48"
    assert args[args.index("--ocr-det-limit-side-len") + 1] == "1280"
    assert args[args.index("--ocr-precision") + 1] == "fp32"
    assert "--ocr-enable-hpi" in args
    assert "--refresh-model" in args
    assert "--refresh-ocr" in args


def test_predict_script_forwards_directory_batch(tmp_path, stub_uv):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "first.pdf").write_bytes(b"PDF")
    output_dir = tmp_path / "out"
    trace_dir = tmp_path / "traces"
    benchmark = tmp_path / "timings.jsonl"
    result = _run(
        "predict.sh",
        str(pdf_dir),
        cwd=tmp_path,
        env={
            "OUTPUT_DIR": str(output_dir),
            "TRACE_DIR": str(trace_dir),
            "BENCHMARK_OUTPUT": str(benchmark),
        },
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index("--pdf-dir") + 1] == str(pdf_dir)
    assert args[args.index("--output-dir") + 1] == str(output_dir)
    assert args[args.index("--trace-dir") + 1] == str(trace_dir)
    assert args[args.index("--benchmark-output") + 1] == str(benchmark)


_LEGACY_DOTENV = (
    "PADDLEOCR_PROFILE=mobile_fast\n"
    "PADDLEOCR_USE_TEXTLINE_ORIENTATION=true\n"
    "PADDLEOCR_DET_MODEL_NAME=\n"
    "PADDLEOCR_REC_MODEL_NAME=\n"
    "PADDLEOCR_ENABLE_HPI=false\n"
    "INFERENCE_RENDER_DPI=300\n"
)


def test_predict_script_reads_dotenv_profile_for_predict_and_download(
    tmp_path: Path, stub_uv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "PADDLEOCR_PROFILE",
        "PADDLEOCR_USE_TEXTLINE_ORIENTATION",
        "PADDLEOCR_DET_MODEL_NAME",
        "PADDLEOCR_REC_MODEL_NAME",
        "PADDLEOCR_ENABLE_HPI",
        "INFERENCE_RENDER_DPI",
        "INSTALL_OCR_PACKAGES",
    ):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(_LEGACY_DOTENV, encoding="utf-8")
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")

    result = _run(
        "predict.sh",
        str(pdf),
        cwd=tmp_path,
        env={"MODEL_DIR": str(tmp_path / "model")},
    )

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
    download = next(argv for argv in _logged(stub_uv) if "download-paddleocr" in argv)
    assert download[download.index("--ocr-profile") + 1] == "mobile_fast"
    for flag in (
        "--ocr-det-model-name",
        "--ocr-rec-model-name",
        "--ocr-textline-orientation",
        "--ocr-enable-hpi",
    ):
        assert flag not in download


def test_predict_script_parses_exported_dotenv_profile(
    tmp_path: Path, stub_uv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "PADDLEOCR_PROFILE",
        "INSTALL_OCR_PACKAGES",
        "DOWNLOAD_OCR_MODELS",
    ):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        'export PADDLEOCR_PROFILE="mobile_fast" # selected profile\n',
        encoding="utf-8",
    )
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")

    result = _run(
        "predict.sh",
        str(pdf),
        cwd=tmp_path,
        env={
            "MODEL_DIR": str(tmp_path / "model"),
            "INSTALL_OCR_PACKAGES": "0",
            "DOWNLOAD_OCR_MODELS": "0",
        },
    )

    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index("--ocr-profile") + 1] == "mobile_fast"


def test_predict_script_dotenv_fast_profile_enables_hpi_setup(
    tmp_path: Path, stub_uv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forbidden = (
        "PADDLEOCR_PROFILE",
        "PADDLEOCR_ENABLE_HPI",
        "PADDLEOCR_USE_TEXTLINE_ORIENTATION",
        "PADDLEOCR_DET_MODEL_NAME",
        "PADDLEOCR_REC_MODEL_NAME",
        "INFERENCE_RENDER_DPI",
    )
    for key in forbidden:
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(_LEGACY_DOTENV, encoding="utf-8")
    _write_stub(
        tmp_path,
        "uname",
        'case "$1" in -m) echo x86_64 ;; *) echo Linux ;; esac',
    )
    log = tmp_path / "all.jsonl"
    monkeypatch.setenv("STUB_ALL_LOG", str(log))
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")

    result = _run(
        "predict.sh",
        str(pdf),
        cwd=tmp_path,
        env={
            "INSTALL_LINUX_PACKAGES": "0",
            "PADDLEOCR_DEVICE": "cpu",
            "MISSING_HPI": "1",
            "MODEL_DIR": str(tmp_path / "model"),
        },
    )

    assert result.returncode == 0, result.stderr
    argvs = [record["argv"] for record in _all_records(log)]
    assert ["run", "--no-sync", "paddleocr", "install_hpi_deps", "cpu"] in argvs
    download = next(argv for argv in argvs if "download-paddleocr" in argv)
    assert download[download.index("--ocr-profile") + 1] == "mobile_fast"


def test_predict_script_caller_env_overrides_mobile_profile(
    tmp_path: Path, stub_uv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")
    result = _run(
        "predict.sh",
        str(pdf),
        cwd=tmp_path,
        env={
            "MODEL_DIR": str(tmp_path / "model"),
            "PADDLEOCR_PROFILE": "mobile_fast",
            "INFERENCE_RENDER_DPI": "320",
            "PADDLEOCR_ENABLE_HPI": "false",
            "PADDLEOCR_USE_TEXTLINE_ORIENTATION": "true",
            "PADDLEOCR_DET_MODEL_NAME": "custom-det",
            "PADDLEOCR_REC_MODEL_NAME": "custom-rec",
        },
    )

    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index("--ocr-profile") + 1] == "mobile_fast"
    assert args[args.index("--render-dpi") + 1] == "320"
    assert "--ocr-textline-orientation" in args
    assert "--no-ocr-enable-hpi" in args
    assert args[args.index("--ocr-det-model-name") + 1] == "custom-det"
    assert args[args.index("--ocr-rec-model-name") + 1] == "custom-rec"
    download = next(argv for argv in _logged(stub_uv) if "download-paddleocr" in argv)
    assert download[download.index("--ocr-profile") + 1] == "mobile_fast"
    assert "--ocr-textline-orientation" in download
    assert "--no-ocr-enable-hpi" in download
    assert download[download.index("--ocr-det-model-name") + 1] == "custom-det"
    assert download[download.index("--ocr-rec-model-name") + 1] == "custom-rec"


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
    tmp_path: Path, stub_uv: Path, monkeypatch: pytest.MonkeyPatch, present: bool
) -> None:
    _write_stub(tmp_path, "uname", "echo Linux")
    _write_stub(tmp_path, "sudo", 'exec "$@"')
    _write_stub(tmp_path, "apt-get", 'echo "apt-get $*"')
    _write_stub(tmp_path, "apt-cache", "exit 1")
    _write_stub(tmp_path, "dpkg", f"exit {int(not present)}")
    monkeypatch.delenv("INSTALL_LINUX_PACKAGES", raising=False)
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")

    result = _run(
        "predict.sh",
        str(pdf),
        cwd=tmp_path,
        env={"MODEL_DIR": str(tmp_path / "missing-model")},
    )

    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    if present:
        assert "apt-get update" not in lines
    else:
        assert lines[:2] == [
            "apt-get update",
            "apt-get install -y --no-install-recommends libgl1 libgomp1 libglib2.0-0",
        ]


@pytest.mark.parametrize(
    ("ocr_device", "expected_install"),
    [
        ("cuda", ["sync", "--extra", "ocr-gpu"]),
        ("cpu", ["sync"]),
    ],
)
def test_predict_script_bootstraps_ocr_hpi_weights_and_checkpoint(
    tmp_path: Path,
    stub_uv: Path,
    monkeypatch: pytest.MonkeyPatch,
    ocr_device: str,
    expected_install: list[str],
) -> None:
    _write_stub(
        tmp_path,
        "uname",
        'case "$1" in -m) echo x86_64 ;; *) echo Linux ;; esac',
    )
    log = tmp_path / "all.jsonl"
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")
    for option in ("MODEL_DIR", "CHECKPOINT_DIR", "DEVICE"):
        monkeypatch.delenv(option, raising=False)

    result = _run(
        "predict.sh",
        str(pdf),
        cwd=tmp_path,
        env={
            "STUB_ALL_LOG": str(log),
            "INSTALL_LINUX_PACKAGES": "0",
            "MISSING_OCR_PACKAGES": "1",
            "PADDLEOCR_DEVICE": ocr_device,
            "PADDLEOCR_PROFILE": "mobile_fast",
            "PADDLEOCR_ENABLE_HPI": "true",
            "MISSING_HPI": "1",
            "MODEL_NAME": "mt5-custom",
        },
    )

    assert result.returncode == 0, result.stderr
    records = _all_records(log)
    argvs = [record["argv"] for record in records]
    assert expected_install in argvs
    if ocr_device == "cpu":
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
        "gpu" if ocr_device == "cuda" else "cpu",
    ] in argvs
    checkpoint = next(
        argv for argv in argvs if "models" in argv and "download-mt5" in argv
    )
    assert checkpoint[checkpoint.index("--model-name") + 1] == "mt5-custom"
    download = next(argv for argv in argvs if "download-paddleocr" in argv)
    assert download[download.index("--ocr-profile") + 1] == "mobile_fast"
    assert download[download.index("--ocr-device") + 1] == ocr_device
    predict = next(record for record in records if "predict" in record["argv"])
    assert predict["uv_no_sync"] == "1"
    args = json.loads(result.stdout)
    assert args[args.index("--ocr-profile") + 1] == "mobile_fast"


@pytest.mark.parametrize(
    ("flag", "env_var", "dataset_id", "dir_name", "expected_subdir"),
    [
        (
            "--docile-test",
            "DOCILE_TEST_DATA_DIR",
            "171adfc338fc42b5bc89d03c5f2b1b1a",
            "test bundle",
            "pdfs",
        ),
        (
            "--docile-val",
            "DOCILE_VAL_DATA_DIR",
            "1b154ac732494dd580f0b3544b7ea5aa",
            "val bundle",
            "val_pdfs",
        ),
    ],
)
def test_predict_script_downloads_and_stages_docile_bundles(
    tmp_path: Path,
    stub_uv: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
    env_var: str,
    dataset_id: str,
    dir_name: str,
    expected_subdir: str,
) -> None:
    directory = tmp_path / dir_name
    monkeypatch.setenv(env_var, str(directory))

    first = _run(
        "predict.sh",
        flag,
        cwd=tmp_path,
        env={"MODEL_DIR": str(tmp_path / "missing-model")},
    )

    assert first.returncode == 0, first.stderr
    assert _logged(stub_uv)[0] == [
        "datasets",
        "download",
        "clearml",
        "--dataset-id",
        dataset_id,
        "--destination-path",
        str(directory),
    ]
    if flag == "--docile-val":
        assert _logged(stub_uv)[1][:2] == ["datasets", "stage-pdfs"]
        assert _logged(stub_uv)[1][_logged(stub_uv)[1].index("--split") + 1] == "val"
        assert _logged(stub_uv)[1][
            _logged(stub_uv)[1].index("--output-dir") + 1
        ] == str(directory / "val_pdfs")
    else:
        assert all(args[:2] != ["datasets", "stage-pdfs"] for args in _logged(stub_uv))
    args = json.loads(first.stdout)
    assert args[args.index("--pdf-dir") + 1] == str(directory / expected_subdir)

    second = _run(
        "predict.sh",
        flag,
        cwd=tmp_path,
        env={"MODEL_DIR": str(tmp_path / "missing-model")},
    )
    assert second.returncode == 0, second.stderr
    downloads = [
        args
        for args in _logged(stub_uv)
        if args[:3] == ["datasets", "download", "clearml"]
    ]
    assert len(downloads) == 1


def test_predict_script_single_docile_id_downloads_test_bundle(
    tmp_path: Path, stub_uv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "single bundle"
    monkeypatch.setenv("DOCILE_TEST_DATA_DIR", str(directory))

    result = _run(
        "predict.sh",
        "first",
        cwd=tmp_path,
        env={"MODEL_DIR": str(tmp_path / "missing-model")},
    )

    assert result.returncode == 0, result.stderr
    commands = _logged(stub_uv)
    assert commands[0][:3] == ["datasets", "download", "clearml"]
    args = json.loads(result.stdout)
    assert args[args.index("--pdf") + 1] == str(directory / "pdfs/first.pdf")


def test_evaluate_body_downloads_model_and_dataset_when_missing(
    tmp_path: Path, stub_uv: Path
) -> None:
    checkpoint = tmp_path / "model" / "best.pt"
    dataset = tmp_path / "prepared.parquet"
    raw_dir = tmp_path / "raw"
    output = tmp_path / "out" / "run"
    result = _run(
        "evaluate_body.sh",
        cwd=tmp_path,
        env={
            "CHECKPOINT_PATH": str(checkpoint),
            "MODEL_NAME": "mt5-published",
            "DATASET_PATH": str(dataset),
            "RAW_DIR": str(raw_dir),
            "OUTPUT_DIR": str(output),
        },
    )

    assert result.returncode == 0, result.stderr
    commands = _logged(stub_uv)
    assert commands[0][:2] == ["models", "download"]
    assert commands[0][commands[0].index("--name") + 1] == "mt5-published"
    assert commands[0][commands[0].index("--destination-path") + 1] == str(
        checkpoint.parent
    )
    assert commands[1][:3] == ["datasets", "download", "clearml"]
    assert commands[1][commands[1].index("--dataset-id") + 1] == (
        "1b154ac732494dd580f0b3544b7ea5aa"
    )
    assert commands[1][commands[1].index("--destination-path") + 1] == str(raw_dir)
    assert commands[2][:2] == ["preprocess", "mt5"]
    assert commands[2][commands[2].index("--source-path") + 1] == str(
        raw_dir / "raw.parquet"
    )
    assert commands[2][commands[2].index("--output-path") + 1] == str(dataset)
    assert commands[3][:2] == ["evaluate", "mt5"]
    assert commands[3][commands[3].index("--checkpoint-path") + 1] == str(checkpoint)
