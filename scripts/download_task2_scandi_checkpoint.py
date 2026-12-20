"""Resumable ranged download for the Scandinavian EmbeddingGemma checkpoint."""

from __future__ import annotations

import os
from pathlib import Path

import requests
from huggingface_hub import HfApi, hf_hub_url, snapshot_download


REPO = "emillykkejensen/EmbeddingGemma-Scandi-300m"
FILENAME = "model.safetensors"
OUTPUT = Path(__file__).resolve().parents[1] / ".models/embeddinggemma-scandi-300m/model.safetensors"
CHUNK_SIZE = 32 * 1024 * 1024


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPO, local_dir=str(OUTPUT.parent), ignore_patterns=[FILENAME])
    info = HfApi().model_info(REPO, files_metadata=True)
    target = next(item for item in info.siblings if item.rfilename == FILENAME)
    total = target.size
    url = hf_hub_url(REPO, FILENAME, revision=info.sha)
    session = requests.Session()

    # The Hub's metadata endpoint returns a signed file URL. Resolve it once,
    # then refresh it if the signature expires during the multi-chunk transfer.
    def signed_url() -> str:
        response = session.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=90)
        response.close()
        response.raise_for_status()
        return response.url

    output_part = OUTPUT.with_suffix(".safetensors.part")
    offset = output_part.stat().st_size if output_part.exists() else 0
    if offset > total:
        output_part.unlink()
        offset = 0
    print(f"Resuming {REPO}/{FILENAME}: {offset:,}/{total:,} bytes", flush=True)

    while offset < total:
        end = min(offset + CHUNK_SIZE - 1, total - 1)
        for attempt in range(5):
            try:
                response = session.get(
                    signed_url(),
                    headers={"Range": f"bytes={offset}-{end}"},
                    stream=True,
                    timeout=(30, 120),
                )
                if response.status_code != 206:
                    raise RuntimeError(f"Expected HTTP 206, got {response.status_code}")
                with output_part.open("ab") as stream:
                    for data in response.iter_content(chunk_size=1024 * 1024):
                        if data:
                            stream.write(data)
                response.close()
                offset = end + 1
                print(f"Downloaded {offset:,}/{total:,} bytes", flush=True)
                break
            except Exception:
                if attempt == 4:
                    raise
        else:
            raise RuntimeError("Chunk download failed")

    output_part.replace(OUTPUT)
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
