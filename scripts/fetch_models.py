"""Download the model weights listed under `files` in config.toml and record their SHA-256.

    uv run python scripts/fetch_models.py          # make fetch-models
    uv run python scripts/fetch_models.py --force  # download again

URLs are `hf://<owner>/<repo>/<filename>` (Hugging Face). Hashes go to models/manifest.json. On first
download the hash is recorded ("trust on first use"); afterwards a mismatch is an error. Copy the hashes
into MODELS.md. Checkpoints are unpickled by torch when loaded (msst uses weights_only=False), so only
fetch from the sources listed in MODELS.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import load_config  # noqa: E402


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_hf(spec: str, dest: Path) -> None:
    from huggingface_hub import hf_hub_download, list_repo_files
    from huggingface_hub.errors import EntryNotFoundError, GatedRepoError

    owner, repo, filename = spec.split("/", 2)
    repo_id = f"{owner}/{repo}"
    try:
        cached = hf_hub_download(repo_id=repo_id, filename=filename)
    except EntryNotFoundError:
        files = list_repo_files(repo_id)
        raise SystemExit(f"{filename} is not in {repo_id}. Files there:\n  " + "\n  ".join(files)
                         + "\nUpdate the `files`/`config`/`checkpoint` entries in config.toml.") from None
    except GatedRepoError:
        raise SystemExit(f"{repo_id} is gated: request access at https://huggingface.co/{repo_id} "
                         "and log in with `hf auth login` (or set HF_TOKEN).") from None
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    cfg = load_config(args.config)
    manifest_path = cfg.path("models/manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    failures = 0
    for name, spec in cfg.models.items():
        for item in spec.get("files", []):
            url, dest = item["url"], cfg.path(item["path"])
            key = item["path"]
            print(f"[{name}] {url}")
            try:
                if dest.exists() and not args.force:
                    print("  already present")
                elif url.startswith("hf://"):
                    download_hf(url[len("hf://"):], dest)
                else:
                    raise SystemExit(f"unsupported URL scheme: {url}")
            except SystemExit:
                raise
            except Exception as err:  # keep going; report at the end
                print(f"  FAILED: {err}")
                failures += 1
                continue
            digest = sha256_of(dest)
            known = item.get("sha256") or manifest.get(key, {}).get("sha256")
            if known and known != digest:
                print(f"  SHA-256 MISMATCH: expected {known}, got {digest}. Delete the file and investigate.")
                failures += 1
                continue
            manifest[key] = {"url": url, "sha256": digest, "bytes": dest.stat().st_size,
                             "recorded": manifest.get(key, {}).get("recorded")
                             or datetime.now(UTC).isoformat(timespec="seconds")}
            print(f"  sha256 {digest}  ({dest.stat().st_size / 1e6:.1f} MB)")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nWrote {manifest_path}. Copy new hashes into MODELS.md.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
