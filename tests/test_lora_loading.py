"""CPU-only checks against the installed upstream LoRA loader, no base weights."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

from animal_voice.common import file_hash
from animal_voice.runner import load_verified_lora

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "stable_audio_3", "safetensors"))
ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(AVAILABLE, "Requires the verified SA3 environment; CPU only")
class LoraLoadingTests(unittest.TestCase):
    def setUp(self):
        import torch
        from stable_audio_3 import StableAudioModel
        from stable_audio_3.models.lora import save_lora_safetensors
        self.torch, self.save = torch, save_lora_safetensors
        self.temp = tempfile.TemporaryDirectory(prefix="lora_contract_", dir=ROOT / "tests")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "adapter.safetensors"
        network = torch.nn.Module()
        network.model = torch.nn.Module()
        network.model.transformer = torch.nn.Module()
        network.model.transformer.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
        network.conditioner = torch.nn.Module()
        network.pretransform = torch.nn.Module()
        self.model = StableAudioModel(network, {"model_type": "diffusion_cond"}, "cpu", False)
        self.prefix = "transformer.layers.0.parametrizations.weight.0."
        self.state = {self.prefix + "lora_A": torch.tensor([[.25, .5]]), self.prefix + "lora_B": torch.tensor([[.75], [1.]])}
        self.metadata = {"rank": 1, "alpha": 1, "adapter_type": "lora", "include": ["transformer.layers"]}

    def run_load(self):
        self.save(self.state, self.metadata, self.path)
        return load_verified_lora(self.model, {"adapter_path": str(self.path), "adapter_sha256": file_hash(self.path), "adapter_strength": .5}, self.torch)

    def test_all_weights_loaded_exactly_with_dtype_conversion(self):
        result = self.run_load()["verification"]
        self.assertEqual((result["loaded_tensor_count"], result["applied_layer_count"], result["verified_elements"]), (2, 1, 4))
        self.assertTrue(result["exact_after_runtime_dtype_conversion"])
        self.assertEqual(result["file_dtypes"], ["torch.float16"])
        self.assertEqual(result["runtime_dtypes"], ["torch.float32"])

    def test_missing_B_rejected_instead_of_silent_zero(self):
        del self.state[self.prefix + "lora_B"]
        with self.assertRaisesRegex(ValueError, "张量键不完整"):
            self.run_load()

    def test_wrong_include_rejected_instead_of_zero_layers(self):
        self.metadata["include"] = ["missing_layer"]
        with self.assertRaisesRegex(ValueError, "未应用到任何"):
            self.run_load()

    def test_unmatched_extra_tensor_rejected(self):
        self.state["missing_layer.parametrizations.weight.0.lora_A"] = self.torch.ones(1, 2)
        with self.assertRaisesRegex(ValueError, "张量键不完整"):
            self.run_load()

    def test_nonfinite_file_rejected(self):
        self.state[self.prefix + "lora_B"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "有限浮点数"):
            self.run_load()

    def test_incompatible_shape_rejected(self):
        self.state[self.prefix + "lora_B"] = self.torch.ones(3, 1)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            self.run_load()

    def test_changed_loaded_weight_rejected(self):
        original = self.model.load_lora
        def corrupt(paths):
            original(paths)
            layer = self.model.model.model.transformer.layers[0].parametrizations.weight[0]
            with self.torch.no_grad():
                layer.lora_B.add_(1)
        self.model.load_lora = corrupt
        with self.assertRaisesRegex(ValueError, "权重与文件不一致"):
            self.run_load()


if __name__ == "__main__":
    unittest.main()
