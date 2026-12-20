"""Resume the user-authorized XL-LEXEME model download into .models/xl-lexeme."""

import traceback
from huggingface_hub import snapshot_download

if __name__ == "__main__":
    try:
        print("Resuming public XL-LEXEME download", flush=True)
        local = snapshot_download(
            repo_id="pierluigic/xl-lexeme",
            local_dir=".models/xl-lexeme",
            max_workers=1,
        )
        print(f"Complete: {local}", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
