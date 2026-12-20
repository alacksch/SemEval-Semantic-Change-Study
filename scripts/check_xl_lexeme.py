"""Offline smoke check for the local XL-LEXEME model snapshot."""

from __future__ import annotations

import traceback

try:
    from transformers import AutoModel, AutoTokenizer

    path = ".models/xl-lexeme"
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    print("Target marker ids:", tokenizer.encode("<t>kvinna</t> exempel"), flush=True)
    model = AutoModel.from_pretrained(path, local_files_only=True)
    print("Loaded hidden size:", model.config.hidden_size, flush=True)
except BaseException:
    traceback.print_exc()
    raise
