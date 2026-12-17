"""Single-GPU cat-label pilot LoRA training using pinned SA3 loss.

Adapter-only Lightning checkpoints retain optimizer/step state and restore
frozen base tensors from verified source weights. Safetensors are for inference. Test audio is never included in the training loader.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, write_json
from animal_voice.planning import validate_config
from animal_voice.runner import resolve_local_sa3, select_gpu


def read_manifest(path):
    from conditions import caption, validate_condition
    protocol = json.loads((path.parent / "protocol.json").read_text(encoding="utf-8"))
    if file_hash(path) != protocol["manifest_sha256"]:
        raise ValueError("Prepared manifest changed")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    parts = {key: [] for key in ("train", "validation", "test")}
    seen, owners = set(), {}
    for row in rows:
        if row["audio_id"] in seen or row["split"] not in parts:
            raise ValueError("Duplicate ID or invalid partition")
        seen.add(row["audio_id"])
        validate_condition(row["condition"])
        if row["prompt"] != caption(row["condition"]):
            raise ValueError("Training prompt does not match condition contract")
        for key in ("sha256", "source_pcm_sha256", "source_group"):
            if row.get(key) is not None:
                identity = (key, row[key])
                if identity in owners and owners[identity] != row["split"]:
                    raise ValueError("Cross-split identity overlap")
                owners[identity] = row["split"]
        # Resolve portable prepared paths under this manifest, never stale host paths.
        row["path"] = str((path.parent / row["relative_path"]).resolve())
        if not Path(row["path"]).is_relative_to(path.parent.resolve()):
            raise ValueError("Prepared audio path escapes dataset")
        parts[row["split"]].append(row)
    panel = set(protocol["validation_panel_ids"])
    parts["validation"] = [row for row in parts["validation"] if row["audio_id"] in panel]
    if len(parts["train"]) < 20 or len(parts["validation"]) != len(panel) or len(panel) < 5:
        raise ValueError("Insufficient data or incomplete frozen validation panel")
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path("configs/stable_audio_3_base_local.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--max-minutes", type=float, default=30)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not 1 <= args.steps <= 5000 or not 1 <= args.batch_size <= 8 or not 1 <= args.rank <= 64:
        raise ValueError("Invalid bounded pilot configuration")
    if not 0 < args.learning_rate <= 1e-3 or not 0 < args.max_minutes <= 120 or args.checkpoint_every < 1:
        raise ValueError("Invalid learning rate, time budget, or checkpoint interval")
    parts = read_manifest(args.manifest)
    config = json.loads(args.model_config.read_text(encoding="utf8"))
    validate_config(config)
    if not config.get("local_model_dir") or config["model_id"] != "small-sfx-base":
        raise ValueError("Training requires the verified local base checkpoint")
    if args.output_dir.exists() and not args.resume:
        raise ValueError("Output exists; use a new directory or explicit resume checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = select_gpu()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", WANDB_DISABLED="true")
    import numpy as np
    import soundfile as sf
    import torch
    import pytorch_lightning as pl
    from stable_audio_3.loading_utils import load_diffusion_cond
    from stable_audio_3.models.lora import get_lora_params, get_lora_state_dict, save_lora_safetensors
    from stable_audio_3.training.diffusion import DiffusionCondTrainingWrapper
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("A currently allocated CUDA device is required")
    pl.seed_everything(args.seed, workers=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    manifest_hash = file_hash(args.manifest)
    record = {"schema_version": "animal-voice-training-v1", "status": "loading", "selected_cuda_device": selected,
              "manifest_sha256": manifest_hash, "split_counts": {k: len(v) for k, v in parts.items()},
              "test_data_used_for_optimization": False, "label_quality": "Cat Sound Classification Dataset V2: 50 public author-labelled samples, mixed emotion/behavior labels, no subjective emotion ground truth",
              "data_protocol": json.loads((args.manifest.parent / "protocol.json").read_text(encoding="utf-8")),
              "base_training_script_sha256": file_hash(ROOT / "tools/train_animal_lora.py"),
              "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "training_script_sha256": file_hash(__file__), "seed": args.seed,
              "resume_semantics": "Restores full model/optimizer/step state. Minibatch order across interruption is not claimed bitwise identical."}
    previous_record = args.output_dir / "training.json"
    if args.resume and previous_record.exists():
        archive = args.output_dir / "history" / f"attempt_{time.time_ns()}.json"
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_record, archive)
        record["previous_attempt_record"] = str(archive)
    write_json(args.output_dir / "training.json", record)
    try:
        effective, weights, provenance = resolve_local_sa3(config)
        model = load_diffusion_cond(effective, weights, device="cuda", model_half=False)
        model.eval().requires_grad_(False)
        model.pretransform.enable_grad = False
        sample_rate = int(model.sample_rate)
        ratio = int(model.pretransform.downsampling_ratio)
        sample_size = math.ceil(5 * sample_rate / ratio) * ratio
        lora_config = {"rank": args.rank, "alpha": args.rank, "adapter_type": "lora", "dropout": 0.0,
                       "include": ["transformer.layers"], "exclude": ["seconds_total"]}

        class AudioDataset(torch.utils.data.Dataset):
            def __init__(self, rows):
                self.rows = rows
                for row in rows:
                    if file_hash(row["path"]) != row["sha256"]:
                        raise ValueError("Prepared audio hash mismatch: " + str(row["audio_id"]))

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, index):
                row = self.rows[index]
                audio, rate = sf.read(row["path"], dtype="float32", always_2d=True)
                if rate != sample_rate or audio.shape[1] != 2 or not np.isfinite(audio).all():
                    raise ValueError("Expected prepared finite stereo audio at model sample rate")
                valid = min(len(audio), sample_size)
                tensor = torch.zeros(2, sample_size)
                tensor[:, :valid] = torch.from_numpy(audio[:valid].T.copy())
                mask = torch.arange(sample_size) < valid
                return tensor, {"prompt": row["prompt"], "seconds_total": valid/sample_rate,
                                "padding_mask": [mask], "audio_id": str(row["audio_id"])}

        def collate(batch):
            return torch.stack([a for a, _ in batch]), [m for _, m in batch]

        train_loader = torch.utils.data.DataLoader(AudioDataset(parts["train"]), batch_size=args.batch_size,
                                                  shuffle=True, num_workers=0, collate_fn=collate)
        val_loader = torch.utils.data.DataLoader(AudioDataset(parts["validation"]), batch_size=1,
                                                shuffle=False, num_workers=0, collate_fn=collate)

        class ResumableWrapper(DiffusionCondTrainingWrapper):
            def training_step(self, batch, batch_idx):
                outputs = super().training_step(batch, batch_idx)
                loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
                if loss is not None and not bool(torch.isfinite(loss).all()):
                    raise RuntimeError("Non-finite training loss before optimizer update")
                return outputs

            def on_save_checkpoint(self, checkpoint):
                # Retain only trainable adapter tensors; base weights are immutable.
                trainable_names = {name for name, param in self.named_parameters() if param.requires_grad}
                checkpoint["state_dict"] = {name: value for name, value in checkpoint["state_dict"].items() if name in trainable_names}
                checkpoint["adapter_only_state"] = True
                checkpoint["animal_voice_manifest_sha256"] = manifest_hash
                checkpoint["animal_voice_base_revision"] = config["revision"]
                checkpoint["animal_voice_lora_config"] = lora_config
                checkpoint["animal_voice_rng"] = {"python": random.getstate(), "torch": torch.get_rng_state(),
                                                   "cuda": torch.cuda.get_rng_state_all()}

            def on_load_checkpoint(self, checkpoint):
                if checkpoint.get("animal_voice_manifest_sha256") != manifest_hash or checkpoint.get("animal_voice_base_revision") != config["revision"]:
                    raise ValueError("Resume checkpoint belongs to a different data/model revision")
                if checkpoint.get("animal_voice_lora_config") != lora_config:
                    raise ValueError("Resume adapter configuration changed")
                optimizer_states = checkpoint.get("optimizer_states", [])
                if not isinstance(optimizer_states, list) or not optimizer_states:
                    raise ValueError("Resume checkpoint does not contain optimizer state")
                record["resumed_global_step"] = int(checkpoint.get("global_step", 0))
                record["resumed_optimizer_count"] = len(optimizer_states)
                record["resumed_optimizer_state_count"] = sum(len(item.get("state", {})) for item in optimizer_states)
                write_json(args.output_dir / "training.json", record)
                if checkpoint.get("adapter_only_state"):
                    current = self.state_dict()
                    if any(key not in current for key in checkpoint["state_dict"]):
                        raise ValueError("Unexpected adapter state keys")
                    current.update(checkpoint["state_dict"])
                    checkpoint["state_dict"] = current
                rng = checkpoint.get("animal_voice_rng")
                if rng:
                    random.setstate(rng["python"])
                    torch.set_rng_state(rng["torch"].cpu())
                    torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])

            def on_validation_epoch_start(self):
                self.validation_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
                pl.seed_everything(20261102, workers=True)

            def on_validation_epoch_end(self):
                # The pinned upstream helper only logs to W&B/Comet and silently
                # ignores CSVLogger. These buckets contain Python loss.item floats.
                metrics, counts, values = {}, {}, []
                for name, bucket in self.validation_step_outputs.items():
                    if not bucket:
                        continue
                    if not all(math.isfinite(float(value)) for value in bucket):
                        raise RuntimeError("Non-finite validation loss")
                    metrics[name] = sum(float(value) for value in bucket) / len(bucket)
                    counts[name] = len(bucket)
                    values.extend(float(value) for value in bucket)
                if values:
                    metrics["val/avg_loss"] = sum(values) / len(values)
                    self.logger.log_metrics(metrics, step=int(self.global_step))
                    self.logger.save()
                    record["validation_metrics"] = {"global_step": int(self.global_step), "metrics": metrics, "bucket_counts": counts}
                    write_json(args.output_dir / "training.json", record)
                for name in self.validation_step_outputs:
                    self.validation_step_outputs[name] = []
                python_rng, numpy_rng, cpu_rng, cuda_rng = self.validation_rng
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state_all(cuda_rng)

        wrapper = ResumableWrapper(model, mask_loss_weight=1.0, mask_padding_attention=True,
            silence_extension_scale_seconds=0.0, use_ema=False, pre_encoded=False,
            optimizer_configs={"diffusion": {"optimizer": {"type": "AdamW", "config": {
                "lr": args.learning_rate, "weight_decay": 0.01, "betas": [0.9, 0.95]}}}},
            timestep_sampler="trunc_logit_normal", inpainting_config={"mask_kwargs": {"mask_type_probabilities": [0.0, 1.0, 0.0]}},
            use_effective_length_for_schedule=True, sample_rate=sample_rate, sample_size=sample_size,
            lora_config=lora_config, log_every_n_steps=10, ot_coupling=False, base_precision="bf16")
        trainable = list(get_lora_params(model.model)) + list(get_lora_params(model.conditioner))
        if not trainable or any(not p.requires_grad for p in trainable):
            raise RuntimeError("No trainable adapter parameters")
        trainable_ids = {id(p) for p in trainable}
        if any(p.requires_grad and id(p) not in trainable_ids for p in model.parameters()):
            raise RuntimeError("A base parameter was accidentally left trainable")
        record.update(status="training", model=provenance, lora_config=lora_config,
                      trainable_parameters=sum(p.numel() for p in trainable),
                      total_parameters=sum(p.numel() for p in model.parameters()))
        write_json(args.output_dir / "training.json", record)

        class Progress(pl.Callback):
            def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
                step = int(trainer.global_step)
                loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
                if loss is not None and not bool(torch.isfinite(loss).all()):
                    raise RuntimeError("Non-finite training loss")
                if step % 10 == 0 or step == 1:
                    record.update(global_step=step, last_loss=float(loss.detach()) if loss is not None else None,
                                  elapsed_seconds=time.monotonic()-started,
                                  peak_allocated_vram_bytes=torch.cuda.max_memory_allocated())
                    write_json(args.output_dir / "training.json", record)
                    print(json.dumps({k: record.get(k) for k in ["global_step", "last_loss", "elapsed_seconds", "peak_allocated_vram_bytes"]}), flush=True)
                if (time.monotonic()-started) / 60 > args.max_minutes:
                    trainer.should_stop = True
                    record["stop_reason"] = "wall_time_budget"

        checkpoint = pl.callbacks.ModelCheckpoint(dirpath=str(args.output_dir / "checkpoints"),
            every_n_train_steps=args.checkpoint_every, save_last=True, save_top_k=1, monitor="step", mode="max")
        trainer = pl.Trainer(accelerator="gpu", devices=1, precision="bf16-mixed", max_steps=args.steps,
            default_root_dir=str(args.output_dir), logger=pl.loggers.CSVLogger(str(args.output_dir), name="metrics"),
            callbacks=[checkpoint, Progress()], enable_progress_bar=False, enable_model_summary=False,
            gradient_clip_val=1.0, log_every_n_steps=1, num_sanity_val_steps=0, check_val_every_n_epoch=None,
            val_check_interval=args.steps, limit_val_batches=1.0)
        try:
            if not args.resume:
                trainer.validate(wrapper, dataloaders=val_loader, verbose=False)
                record["baseline_validation_metrics"] = record["validation_metrics"]
                write_json(args.output_dir / "training.json", record)
                pl.seed_everything(args.seed, workers=True)
            trainer.fit(wrapper, train_loader, val_loader, ckpt_path=str(args.resume) if args.resume else None)
            if record.get("validation_metrics", {}).get("global_step") != int(trainer.global_step):
                trainer.validate(wrapper, dataloaders=val_loader, verbose=False)
            record["status"] = "complete" if trainer.global_step >= args.steps else "time_budget_stopped"
        except BaseException as exc:
            record.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record.update(global_step=int(trainer.global_step), elapsed_seconds=time.monotonic()-started,
                          peak_allocated_vram_bytes=torch.cuda.max_memory_allocated())
            if trainer.global_step > 0:
                trainer.save_checkpoint(str(args.output_dir / "resume.ckpt"))
                adapter = args.output_dir / "condition_lora.safetensors"
                state = {**get_lora_state_dict(model.model), **get_lora_state_dict(model.conditioner)}
                save_lora_safetensors(state, lora_config, adapter)
                record.update(adapter_path=str(adapter.resolve()), adapter_sha256=file_hash(adapter),
                              adapter_tensors=len(state), resume_checkpoint=str((args.output_dir / "resume.ckpt").resolve()))
            write_json(args.output_dir / "training.json", record)
    except BaseException as exc:
        record.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        record.setdefault("error", f"{type(exc).__name__}: {exc}")
        record["elapsed_seconds"] = time.monotonic() - started
        raise
    finally:
        write_json(args.output_dir / "training.json", record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
