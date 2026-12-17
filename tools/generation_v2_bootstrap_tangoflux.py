"""Create a project-local TangoFlux environment while preserving platform CUDA Torch."""
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("TINGJIAN_GPU_PYTHON") or sys.executable).absolute()
ENV = ROOT / ".venv-tangoflux"


def main():
    if os.name != "posix" or not BASE.is_file():
        raise RuntimeError("Run this bootstrap on the authorized lab host only")
    runtime_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    base_info = json.loads(subprocess.check_output([str(BASE), "-c",
        "import importlib.metadata as m,json,site; print(json.dumps({'torch':m.version('torch'),'site':site.getsitepackages()}))"], env=runtime_env))
    if base_info["torch"] != "2.8.0+cu128":
        raise ValueError("Platform Torch changed; stop rather than replace it")
    if not ENV.exists():
        subprocess.run([str(BASE), "-m", "venv", str(ENV)], check=True, env=runtime_env)
    python = ENV / "bin/python"
    site_dir = next((ENV / "lib").glob("python*/site-packages"))
    base_site = [p for p in base_info["site"] if Path(p).resolve().is_relative_to(BASE.parent.parent.resolve())]
    if not base_site:
        raise ValueError("No verified platform package directory")
    (site_dir / "platform_torch_runtime.pth").write_text("\n".join(base_site) + "\n")
    constraints = ROOT / "reports/generation_v2_tangoflux_torch_constraints.txt"
    constraints.parent.mkdir(exist_ok=True)
    constraints.write_text("torch==2.8.0+cu128\n")
    wheelhouse = ROOT / "vendor/tangoflux_wheels"
    install_options = []
    if wheelhouse.is_dir():
        manifest = json.loads((wheelhouse / "sha256_manifest.json").read_text())
        for item in manifest["files"]:
            path = (wheelhouse / item["file"]).resolve()
            if not path.is_relative_to(wheelhouse.resolve()) or path.stat().st_size != item["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("Transferred wheel checksum does not match the local download")
        install_options = ["--no-index", "--find-links", str(wheelhouse)]
    subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", *install_options,
                    "-c", str(constraints), "-r", str(ROOT / "configs/generation_v2_tangoflux_requirements.txt"),
                    "--report", str(ROOT / "reports/generation_v2_tangoflux_pip_install.json")], check=True, env=runtime_env)
    probe = """
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import importlib.metadata as m,importlib.util,json,torch
from transformers import T5Config,T5EncoderModel,T5TokenizerFast
from diffusers import AutoencoderOobleck,FluxTransformer2DModel,FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import compute_density_for_timestep_sampling
assert torch.__version__=='2.8.0+cu128'
print(json.dumps({k:m.version(k) for k in ['torch','transformers','diffusers','accelerate','huggingface-hub','tokenizers','numpy','soundfile']}))
"""
    result = subprocess.check_output([str(python), "-c", probe], env=runtime_env, text=True)
    (ROOT / "reports/generation_v2_tangoflux_import_check.json").write_text(result)
    freeze = subprocess.check_output([str(python), "-m", "pip", "freeze"], env=runtime_env, text=True)
    (ROOT / "reports/generation_v2_tangoflux_freeze.txt").write_text(freeze)
    print(result)


if __name__ == "__main__":
    main()
