"""Mirror the selected TTS assets from the GitHub release into a Hugging Face repo.

Designed to run on GitHub Actions bandwidth (release -> runner -> Hub), so a slow
local connection is never involved. Also runnable locally.

Idempotent: files already in the Hub repo with a matching sha256 (LFS) or size
(small blobs) are skipped. Every download is sha256-verified before upload, and
the whole set is re-verified afterwards.

Token resolution (never printed): HF_TOKEN env var, else --token-file, else a
`.config` file at the repo root containing `HF_TOKEN=...`. That file is
gitignored; on Actions use the HF_TOKEN repository secret instead.

  python scripts/upload-weights-to-hf.py --dry-run
  python scripts/upload-weights-to-hf.py

Requires: huggingface_hub >= 1.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

def find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    return Path(__file__).resolve().parents[1]


REPO_ROOT = find_repo_root()
DEFAULT_OBJECTS = Path(__file__).with_name("weights-objects.json")
DEFAULT_REPO = "AletheiaTech/mytools.help"
CHUNK = 1024 * 1024


def log(message: str) -> None:
    print(message, flush=True)


def resolve_token(token_file: str | None) -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token.strip()
    candidates = [Path(token_file)] if token_file else [REPO_ROOT / ".config"]
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "HF_TOKEN" and value.strip():
                return value.strip()
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, retries: int = 4) -> None:
    last = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "mytools-tts-mirror"})
            with urllib.request.urlopen(request, timeout=1800) as response, dest.open("wb") as handle:
                for block in iter(lambda: response.read(CHUNK), b""):
                    handle.write(block)
            return
        except Exception as error:  # noqa: BLE001 - network retry boundary
            last = error
            dest.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(5 * attempt)
    raise RuntimeError(f"download failed after {retries} attempts: {url}: {last}")


def remote_files(api: HfApi, repo: str) -> dict:
    info = api.model_info(repo, files_metadata=True)
    result = {}
    for sibling in info.siblings or []:
        lfs = getattr(sibling, "lfs", None)
        sha = None
        if isinstance(lfs, dict):
            sha = lfs.get("sha256")
        elif lfs is not None:
            sha = getattr(lfs, "sha256", None)
        result[sibling.rfilename] = {"size": getattr(sibling, "size", None), "sha256": sha}
    return result


def matches(remote: dict | None, obj: dict) -> bool:
    if not remote:
        return False
    if remote.get("sha256"):
        return remote["sha256"] == obj["sha256"]
    return remote.get("size") == obj["sizeBytes"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", default=str(DEFAULT_OBJECTS))
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    token = resolve_token(args.token_file)
    if not token and not args.dry_run:
        log("No HF token found (HF_TOKEN env, --token-file, or gitignored .config).")
        return 1
    api = HfApi(token=token)
    objects = json.loads(Path(args.objects).read_text(encoding="utf-8"))["objects"]

    remote = remote_files(api, args.repo)
    todo = [o for o in objects if args.force or not matches(remote.get(o["key"]), o)]
    skipped = len(objects) - len(todo)
    log(f"repo={args.repo} objects={len(objects)} skipped={skipped} to_upload={len(todo)}")
    for obj in todo:
        log(f"  PLAN {obj['key']} ({obj['sizeBytes']} bytes)")
    if args.dry_run:
        log("DRY RUN - nothing uploaded.")
        return 0
    if not todo:
        log("Nothing to upload.")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for start in range(0, len(todo), args.batch):
                batch = todo[start:start + args.batch]
                operations = []
                for obj in batch:
                    body = tmp_path / obj["key"]
                    download(obj["url"], body)
                    actual = sha256_file(body)
                    if actual != obj["sha256"]:
                        raise RuntimeError(f"{obj['key']}: sha256 {actual} != {obj['sha256']}")
                    operations.append(CommitOperationAdd(path_in_repo=obj["key"], path_or_fileobj=str(body)))
                for attempt in range(1, 4):
                    try:
                        api.create_commit(
                            repo_id=args.repo,
                            operations=operations,
                            commit_message=f"Mirror {len(operations)} TTS assets from release tts-models-v1.0.0",
                            commit_description="Unmodified upstream weights; sha256 verified. See LICENSE and README.",
                        )
                        break
                    except Exception as error:  # noqa: BLE001 - network retry boundary
                        if attempt == 3:
                            raise
                        log(f"commit attempt {attempt} failed ({error}); retrying")
                        time.sleep(10 * attempt)
                log(f"COMMIT {len(operations)} files ({start + 1}-{start + len(batch)} of {len(todo)})")
                for obj in batch:
                    (tmp_path / obj["key"]).unlink(missing_ok=True)

    remote = remote_files(api, args.repo)
    bad = [o["key"] for o in objects if not matches(remote.get(o["key"]), o)]
    log(f"VERIFY present={len(objects) - len(bad)} missing_or_mismatch={len(bad)}")
    for key in bad:
        log(f"  BAD {key}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())