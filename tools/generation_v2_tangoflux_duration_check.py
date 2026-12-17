"""Measure the publisher's latent-length boundary without padding audio."""
import time

from generation_v2_common import prepare_device, project_path, read_json, save_audio, write_json
from animal_voice.tangoflux_backend import load_tangoflux


def main():
    output = project_path("runs/tangoflux_duration_diagnostic_v2")
    output.mkdir(parents=True, exist_ok=False)
    config = read_json(project_path("configs/tangoflux_v2.json"))
    plan = read_json(project_path("reports/generation_v2_cat_development_plan.json"))
    job = next(row for row in plan["jobs"] if row["duration_seconds"] == 30 and row["seed"] == 17)
    result = {"schema_version": "animal-voice-tangoflux-duration-check-v2", "status": "starting", "job": job,
              "purpose": "Actual native-length measurement and explicitly labeled latent-length experiment; no padding or resampling",
              "cases": []}
    write_json(output / "report.json", result)
    torch, runtime = prepare_device("cuda")
    result["runtime"] = runtime
    network, vae, provenance = load_tangoflux(config, "cuda", torch)
    result["model"] = provenance
    result["vae_config"] = dict(vae.config)
    official_length = network.audio_seq_len
    sample_rate = int(vae.config.sampling_rate)
    requested_frames = int(sample_rate * job["duration_seconds"])
    for case, length in [("publisher_default", official_length), ("explicit_one_extra_latent", official_length + 1)]:
        network.audio_seq_len = length
        started = time.perf_counter()
        with torch.inference_mode():
            latents = network.inference_flow(job["prompt"], duration=job["duration_seconds"],
                num_inference_steps=config["num_inference_steps"], guidance_scale=config["guidance_scale"],
                seed=job["seed"], disable_progress=True)
            wave = vae.decode(latents.transpose(2, 1)).sample[0]
        raw = wave.detach().float().cpu().transpose(0, 1).numpy()
        inference_seconds = time.perf_counter() - started
        target = output / case
        target.mkdir()
        artifact = save_audio(target / "full_decoded.wav", raw, sample_rate)
        row = {"case": case, "configured_latent_length": length, "latent_shape": list(latents.shape),
               "decoded_shape": list(wave.shape), "requested_frames": requested_frames,
               "actual_frames": len(raw), "frame_difference": len(raw) - requested_frames,
               "inference_seconds": inference_seconds, "full_decoded": artifact}
        if len(raw) >= requested_frames:
            row["requested_duration_crop"] = save_audio(target / "requested_duration.wav", raw[:requested_frames], sample_rate)
        result["cases"].append(row)
        write_json(output / "report.json", result)
        print(row, flush=True)
    network.audio_seq_len = official_length
    result["status"] = "complete"
    result["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated()
    write_json(output / "report.json", result)


if __name__ == "__main__":
    main()
