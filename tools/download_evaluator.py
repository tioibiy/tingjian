"""Download only the pinned public evaluator files declared in its config."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import urllib.request

import download_base_model as download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/clap_evaluator.json"))
    parser.add_argument("--direct-cdn", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf8"))
    if config["model_id"] != "laion/clap-htsat-unfused" or not re.fullmatch("[0-9a-f]{40}", config["revision"]):
        raise ValueError("Expected a pinned official CLAP evaluator config")
    download.REPO = config["model_id"]
    download.REVISION = config["revision"]
    download.DEST = (download.ROOT / config["local_model_dir"]).resolve()
    if not download.DEST.is_relative_to(download.ROOT / "models"):
        raise ValueError("Model output must remain in this project's models directory")
    download.DEST.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/models/{download.REPO}/revision/{download.REVISION}?blobs=true"
    with urllib.request.urlopen(url, timeout=45) as response:
        metadata = json.load(response)
    if metadata.get("gated") not in (None, False) or metadata.get("sha") != download.REVISION:
        raise ValueError("Expected a public repository at the pinned revision")
    index = {item["rfilename"]: item for item in metadata["siblings"]}
    items = [index[name] for name in config["required_files"]]
    weight = index[config["expected_weight_file"]]
    if weight.get("lfs", {}).get("sha256") != config["expected_weight_sha256"]:
        raise ValueError("Published weight checksum differs from reviewed evaluator config")
    (download.DEST / "source_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda item: download.fetch(item, args.direct_cdn), items))
    manifest = {"repo": download.REPO, "revision": download.REVISION, "files": results}
    (download.DEST / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps({"complete": True, "files": len(results), "total_bytes": sum(r["bytes"] for r in results)}))


if __name__ == "__main__":
    main()
