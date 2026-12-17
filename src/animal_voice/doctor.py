import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys

PACKAGES = ("torch", "torchaudio", "stable-audio-3", "diffusers", "transformers", "accelerate", "soundfile", "huggingface-hub", "sentencepiece", "scipy")


def environment_report():
    report = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "packages": {}}
    for package in PACKAGES:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = None
        report["packages"][package] = version
    smi = shutil.which("nvidia-smi")
    report["nvidia_smi"] = {"found": bool(smi)}
    if smi:
        try:
            result = subprocess.run([smi, "--query-gpu=index,name,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15, check=False)
            report["nvidia_smi"].update(returncode=result.returncode, gpu_rows=result.stdout.strip().splitlines(), error=result.stderr.strip())
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["nvidia_smi"]["error"] = str(exc)
    # Probe in a child process so a broken CUDA import cannot kill the CLI.
    probe = """import json, torch
r = {'import_ok': True, 'version': torch.__version__, 'compiled_cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(), 'devices': []}
if r['cuda_available']:
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        r['devices'].append({'index': i, 'name': p.name, 'capability': list(torch.cuda.get_device_capability(i)), 'total_memory_bytes': total, 'free_memory_bytes': free})
print(json.dumps(r))
"""
    if importlib.util.find_spec("torch") is None:
        report["torch_runtime"] = {"import_ok": False, "cuda_available": False, "error": "torch 未安装在当前 Python 环境"}
    else:
        try:
            result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=40, check=False)
            if result.returncode:
                report["torch_runtime"] = {"import_ok": False, "error": result.stderr.strip()[-3000:]}
            else:
                report["torch_runtime"] = json.loads(result.stdout.strip().splitlines()[-1])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            report["torch_runtime"] = {"import_ok": False, "error": str(exc)}
    cuda = bool(report["torch_runtime"].get("cuda_available"))
    report["ready_for_model_preflight"] = {
        "stable-audio-3": cuda and all(report["packages"][name] for name in ("torch", "torchaudio", "stable-audio-3", "transformers", "soundfile", "huggingface-hub")),
        "audioldm2": cuda and all(report["packages"][name] for name in ("torch", "diffusers", "transformers", "accelerate", "soundfile", "huggingface-hub", "sentencepiece", "scipy")),
    }
    report["limits"] = "环境可见性检查；未下载模型、执行推理或测量吞吐。驱动能看到 GPU 不等于当前 PyTorch 可用。"
    return report
