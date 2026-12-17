"""Prepare the authorized isolated SA3 environment; never load model weights.

Run with the server's supplied Python, from the fixed project workspace.
Source, dependency resolution, and import-only verification are logged in reports/.
"""
import difflib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time
import zipfile

WORKSPACE = Path(__file__).resolve().parents[1]
COMMIT = "77e0398c26f7d22d801ec1bb036307e8b231f741"
EXPECTED_ARCHIVE_SHA256 = "04e85c047a1f85c3f66976768b1dd02e0774823944c6f1b2229c29e95cba71fe"
ARCHIVE = f"stable-audio-3-{COMMIT}.zip"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def run_logged(args, logfile, env=None, allow_failure=False):
    print("Running:", " ".join(map(str, args)), flush=True)
    with logfile.open("w", encoding="utf-8") as log:
        result = subprocess.run([str(arg) for arg in args], cwd=WORKSPACE, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode and not allow_failure:
        print(logfile.read_text(encoding="utf-8", errors="replace")[-6000:], flush=True)
        raise RuntimeError(f"Command failed ({result.returncode}); see {logfile}")
    return result.returncode


def main():
    if Path.cwd().resolve() != WORKSPACE:
        raise RuntimeError("Bootstrap must run inside the exact authorized project directory")
    reports = WORKSPACE / "reports"
    reports.mkdir(exist_ok=True)
    started = time.time()
    record = {
        "status": "starting", "scope": "isolated environment setup and import only; no weights or GPU compute",
        "workspace": str(WORKSPACE), "base_python": sys.executable, "python": sys.version,
        "upstream_url": "https://github.com/Stability-AI/stable-audio-3", "upstream_commit": COMMIT,
        "inherited_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "framework_deviation": "Upstream pins torch/torchaudio 2.7.1; local source pins changed to 2.8.0 to preserve supplied CUDA 12.8 runtime. Compatibility requires separate real inference.",
        "bootstrap_sha256": sha256(__file__),
    }
    try:
        archive = WORKSPACE / "vendor" / ARCHIVE
        digest = sha256(archive)
        if digest != EXPECTED_ARCHIVE_SHA256:
            raise RuntimeError("Official source archive hash mismatch")
        record["source_archive_sha256"] = digest
        source = WORKSPACE / "vendor" / f"stable-audio-3-{COMMIT}"
        if not source.exists():
            with zipfile.ZipFile(archive) as zip_file:
                for entry in zip_file.infolist():
                    path = (WORKSPACE / "vendor" / entry.filename).resolve()
                    if not path.is_relative_to(source.resolve()):
                        raise RuntimeError("Source archive contains unexpected path")
                    if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                        raise RuntimeError("Source archive contains a symbolic link")
                zip_file.extractall(WORKSPACE / "vendor")
        manifest = source / "pyproject.toml"
        upstream_copy = source / "pyproject.upstream.toml"
        if not upstream_copy.exists():
            upstream_copy.write_bytes(manifest.read_bytes())
        original = upstream_copy.read_text(encoding="utf-8")
        for required in ('"torch==2.7.1"', '"torchaudio==2.7.1"'):
            if original.count(required) != 1:
                raise RuntimeError("Unexpected upstream framework dependency specification")
        modified = original.replace('"torch==2.7.1"', '"torch==2.8.0"').replace('"torchaudio==2.7.1"', '"torchaudio==2.8.0"')
        manifest.write_text(modified, encoding="utf-8")
        diff = "".join(difflib.unified_diff(original.splitlines(keepends=True), modified.splitlines(keepends=True), fromfile="pyproject.upstream.toml", tofile="pyproject.toml"))
        (reports / "sa3_framework_override.diff").write_text(diff, encoding="utf-8")
        record["upstream_pyproject_sha256"] = sha256(upstream_copy)
        record["modified_pyproject_sha256"] = sha256(manifest)
        venv = WORKSPACE / ".venv"
        if not venv.exists():
            run_logged([sys.executable, "-m", "venv", "--system-site-packages", venv], reports / "venv_create.log")
        py = venv / "bin" / "python"
        # The supplied GPU Python is itself a venv. A nested venv only inherits
        # /usr site-packages, not the provider's /opt venv; add its read-only path
        # inside THIS project's environment, never reinstall the GPU framework.
        provider_site = Path(sysconfig.get_paths()["purelib"])
        project_site = Path(subprocess.check_output([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], text=True).strip())
        if not project_site.resolve().is_relative_to(venv.resolve()):
            raise RuntimeError("Unexpected project venv site-packages path")
        (project_site / "provided_gpu_runtime.pth").write_text(str(provider_site) + "\n", encoding="utf-8")
        record["provided_runtime_site_packages"] = str(provider_site)
        isolated_env = os.environ.copy()
        isolated_env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        isolated_env["PIP_REQUIRE_VIRTUALENV"] = "1"
        run_logged([py, "-m", "pip", "install", "--timeout", "20", "--retries", "2", "--constraint", WORKSPACE / "configs" / "constraints_sa3_torch28.txt", "--requirement", WORKSPACE / "configs" / "requirements_sa3_runtime.txt"], reports / "sa3_runtime_install.log", isolated_env)
        run_logged([py, "-m", "pip", "install", "--timeout", "20", "--retries", "2", "--no-deps", "torchaudio==2.8.0"], reports / "torchaudio_install.log", isolated_env)
        run_logged([py, "-m", "pip", "install", "--timeout", "20", "--retries", "2", "--no-deps", "--editable", source], reports / "sa3_install.log", isolated_env)
        # Prevent any model/processor download during import-only verification.
        isolated_env["HF_HUB_OFFLINE"] = "1"
        isolated_env["TRANSFORMERS_OFFLINE"] = "1"
        probe = """import importlib.metadata as m, json, os, sys
from pathlib import Path
import torch
import torchaudio
from stable_audio_3 import StableAudioModel
result = {'python': sys.executable, 'torch': torch.__version__, 'torch_path': torch.__file__, 'compiled_cuda': torch.version.cuda, 'torchaudio': torchaudio.__version__, 'stable_audio_class': StableAudioModel.__name__, 'mask': os.environ.get('CUDA_VISIBLE_DEVICES'), 'packages': {n:m.version(n) for n in ['stable-audio-3','torch','torchaudio','transformers','huggingface-hub','numpy','soundfile','einops','safetensors']}, 'gpu_compute_performed': False, 'models_loaded': False}
Path(sys.argv[1]).write_text(json.dumps(result, indent=2), encoding='utf-8')
print('Import-only verification passed; no model was loaded.')
"""
        run_logged([py, "-c", probe, reports / "sa3_import_check.json"], reports / "sa3_import_check.log", isolated_env)
        run_logged([py, "-m", "pip", "freeze"], reports / "requirements_remote_freeze.txt", isolated_env)
        record["pip_check_exit_code"] = run_logged([py, "-m", "pip", "check"], reports / "pip_check.log", isolated_env, allow_failure=True)
        record["status"] = "imports_verified_no_model_inference" if not record["pip_check_exit_code"] else "imports_verified_dependency_warnings_no_model_inference"
    except BaseException as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record["elapsed_seconds"] = time.time() - started
        (reports / "remote_bootstrap.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
