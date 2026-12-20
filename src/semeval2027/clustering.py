"""Unsupervised context TF-IDF clustering baseline and optional XLM-R extraction."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


def target_context(usage, window: int = 100) -> str:
    """Mask the provided inflected target span and retain local sentence context."""
    start, end = usage.start, usage.end
    left = usage.text[max(0, start - window):start]
    right = usage.text[end:min(len(usage.text), end + window)]
    return f"{left} TARGET {right}"


def context_tfidf(usages, mode: str = "word", window: int = 100):
    contexts = [target_context(u, window) for u in usages]
    if mode == "word":
        vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                     token_pattern=r"(?u)\b\w+\b")
        matrix = vectorizer.fit_transform(contexts)
    elif mode == "char":
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
        matrix = vectorizer.fit_transform(contexts)
    elif mode == "word_char":
        word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                               token_pattern=r"(?u)\b\w+\b").fit_transform(contexts)
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True).fit_transform(contexts)
        matrix = normalize(hstack([word, char], format="csr"))
    else:
        raise ValueError(f"Unknown context feature mode: {mode}")
    return matrix


def _cluster_matrix(usages, x, distance_threshold=0.55, multi_margin=0.0, method="agglomerative", n_clusters=4):
    """Jointly cluster one word across all periods from its row vectors."""
    if len(usages) == 1:
        return {usages[0].key: {"1"}}
    if method == "agglomerative":
        distances = 1.0 - cosine_similarity(x)
        distances = np.maximum(distances, 0.0)
        np.fill_diagonal(distances, 0.0)
        model = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                        distance_threshold=distance_threshold)
        labels = model.fit_predict(distances)
    elif method == "kmeans":
        labels = KMeans(n_clusters=min(n_clusters, len(usages)), n_init=10, random_state=17).fit_predict(x)
    else:
        raise ValueError(f"Unknown clustering method: {method}")
    labels = labels + 1
    result = {u.key: {str(label)} for u, label in zip(usages, labels)}
    if multi_margin > 0 and len(set(labels)) > 1:
        centers = []
        for label in sorted(set(labels)):
            centers.append(np.asarray(x[labels == label].mean(axis=0)).ravel())
        centers = normalize(np.vstack(centers))
        similarities = cosine_similarity(x, centers)
        for i, u in enumerate(usages):
            best = float(similarities[i].max())
            secondary = {str(j + 1) for j, sim in enumerate(similarities[i]) if best - float(sim) <= multi_margin}
            result[u.key] = secondary or result[u.key]
    return result


def cluster_word(usages, mode="word_char", distance_threshold=0.55, multi_margin=0.0, method="agglomerative", n_clusters=4):
    """Jointly cluster a word's usages across periods, preserving shared sense IDs."""
    return _cluster_matrix(usages, context_tfidf(usages, mode), distance_threshold, multi_margin, method, n_clusters)


def cluster_usages(usages, mode="word_char", distance_threshold=0.55, multi_margin=0.0, embeddings=None,
                   method="agglomerative", n_clusters=4):
    groups = {}
    by_word: dict[str, list[int]] = {}
    for i, usage in enumerate(usages):
        by_word.setdefault(usage.word, []).append(i)
    for indices in by_word.values():
        word_usages = [usages[i] for i in indices]
        x = embeddings[indices] if embeddings is not None else context_tfidf(word_usages, mode)
        groups.update(_cluster_matrix(word_usages, x, distance_threshold, multi_margin, method, n_clusters))
    return groups


def extract_transformer_targets(usages, model_name="intfloat/multilingual-e5-small", batch_size=8, device=None, revision=None):
    """Optional contextual extraction: mean the final-layer subwords overlapping offsets.

    Requires optional ``transformers`` and ``torch`` dependencies and a fast tokenizer.
    The saved cache is keyed by model/version/input text/offset, avoiding repeated work.
    """
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the optional extra: pip install -e '.[transformers]'") from exc
    load_name = _cached_model_path(model_name, revision)
    tokenizer = AutoTokenizer.from_pretrained(load_name, use_fast=True,
                                              local_files_only=Path(load_name).exists())
    model = AutoModel.from_pretrained(load_name, local_files_only=Path(load_name).exists())
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    vectors = []
    for offset in range(0, len(usages), batch_size):
        batch = usages[offset:offset + batch_size]
        encoded = tokenizer([u.text for u in batch], padding=True, truncation=True, max_length=256,
                            return_tensors="pt", return_offsets_mapping=True)
        spans = encoded.pop("offset_mapping").numpy()
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            hidden = model(**encoded).last_hidden_state.cpu().numpy()
        for row, usage in enumerate(batch):
            overlap = target_subword_mask(spans[row], usage.start, usage.end)
            if not overlap.any():
                raise ValueError(f"No tokenizer subword overlaps target span for {usage.key}")
            vectors.append(hidden[row, overlap].mean(axis=0))
        if (offset // batch_size + 1) % 50 == 0 or offset + batch_size >= len(usages):
            logging.getLogger(__name__).info("Encoded %d/%d target usages", min(offset + batch_size, len(usages)), len(usages))
    return np.asarray(vectors, dtype=np.float32)


def target_subword_mask(offsets, start: int, end: int):
    """Select all fast-tokenizer subwords whose character spans overlap target."""
    offsets = np.asarray(offsets)
    return (offsets[:, 0] < end) & (offsets[:, 1] > start) & (offsets[:, 1] > offsets[:, 0])


def mean_target_embedding(hidden_state, offsets, start: int, end: int):
    """Pool subword hidden states that overlap the target character span."""
    mask = target_subword_mask(offsets, start, end)
    if not mask.any():
        raise ValueError(f"No token offsets overlap target span [{start}, {end})")
    return np.asarray(hidden_state)[mask].mean(axis=0)


def embedding_cache_path(cache_dir: str | Path, model_name: str, usages, revision=None) -> Path:
    payload = "\n".join(f"{u.key}\t{u.start}\t{u.end}\t{u.text}" for u in usages)
    digest = hashlib.sha256(f"{revision or 'main'}\n{payload}".encode("utf-8")).hexdigest()[:16]
    safe_model = model_name.replace("/", "--").replace("\\", "--").replace(":", "")
    return Path(cache_dir) / f"{safe_model}-{digest}.npz"


def _cached_model_path(model_name, revision=None):
    """Prefer an exact local Hugging Face snapshot when one is already cached."""
    model_path = Path(model_name)
    if model_path.exists():
        return str(model_path)
    hf_home = Path(__import__("os").environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    repo = hf_home / "hub" / ("models--" + model_name.replace("/", "--"))
    ref = revision
    if not ref:
        ref_file = repo / "refs" / "main"
        if ref_file.exists():
            ref = ref_file.read_text(encoding="utf-8").strip()
    if ref:
        snapshot = repo / "snapshots" / ref
        if snapshot.exists():
            return str(snapshot)
    return model_name


def load_or_extract_transformer_targets(usages, cache_dir="outputs/cache/embeddings", model_name="intfloat/multilingual-e5-small", batch_size=8, device=None, revision=None):
    cache = embedding_cache_path(cache_dir, model_name, usages, revision)
    if cache.exists():
        with np.load(cache) as data:
            vectors = data["embeddings"]
        if vectors.shape[0] != len(usages):
            raise ValueError(f"Embedding cache row mismatch in {cache}")
        return vectors
    vectors = extract_transformer_targets(usages, model_name, batch_size, device, revision)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, embeddings=vectors)
    return vectors


def encode_xl_lexeme_texts(texts, model_name="pierluigic/xl-lexeme", batch_size=16,
                           device=None, revision=None, partial_path=None):
    """Encode already target-marked strings with XL-LEXEME mean pooling."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install transformer support with: pip install -e '.[transformers]'") from exc
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)
    model = AutoModel.from_pretrained(model_name, revision=revision)
    model.to(device).eval()
    partial_path = Path(partial_path) if partial_path else None
    progress_path = partial_path.with_suffix(partial_path.suffix + ".json") if partial_path else None
    if partial_path and partial_path.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("rows") != len(texts) or progress.get("model") != model_name:
            raise ValueError(f"Incompatible partial XL-LEXEME cache: {partial_path}")
        vectors = np.lib.format.open_memmap(partial_path, mode="r+")
        start_offset = int(progress["completed"])
    elif partial_path:
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        vectors = np.lib.format.open_memmap(partial_path, mode="w+", dtype=np.float32,
                                            shape=(len(texts), model.config.hidden_size))
        start_offset = 0
        progress_path.write_text(json.dumps({"rows": len(texts), "model": model_name,
                                             "completed": 0}), encoding="utf-8")
    else:
        vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
        start_offset = 0
    for offset in range(start_offset, len(texts), batch_size):
        encoded = tokenizer(texts[offset:offset + batch_size], padding=True,
                            truncation=True, max_length=128, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        vectors[offset:offset + len(encoded["attention_mask"])] = pooled.cpu().numpy()
        if partial_path:
            vectors.flush()
            progress_path.write_text(json.dumps({"rows": len(texts), "model": model_name,
                                                 "completed": min(offset + batch_size, len(texts))}), encoding="utf-8")
        if (offset // batch_size + 1) % 20 == 0 or offset + batch_size >= len(texts):
            print(f"XL-LEXEME encoded {min(offset + batch_size, len(texts))}/{len(texts)} texts", flush=True)
    del model
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError(f"XL-LEXEME returned unexpected embedding shape {vectors.shape}")
    result = np.asarray(vectors, dtype=np.float32).copy()
    if partial_path and partial_path.exists():
        if isinstance(vectors, np.memmap):
            vectors.flush()
            vectors._mmap.close()
        del vectors
        partial_path.unlink()
        progress_path.unlink(missing_ok=True)
    return result


def load_or_extract_xl_lexeme_targets(usages, cache_dir="outputs/cache/embeddings",
                                      model_name="pierluigic/xl-lexeme", batch_size=16,
                                      device=None, revision=None):
    """Encode usage contexts, marking the exact target span with ``<t>`` tags."""
    cache = embedding_cache_path(cache_dir, model_name, usages, revision)
    if cache.exists():
        with np.load(cache) as data:
            vectors = data["embeddings"]
        if vectors.shape[0] != len(usages):
            raise ValueError(f"Embedding cache row mismatch in {cache}")
        return vectors
    examples = [u.text[:u.start] + "<t>" + u.text[u.start:u.end] + "</t>" + u.text[u.end:]
                for u in usages]
    partial = cache.with_suffix(cache.suffix + ".partial.npy")
    vectors = encode_xl_lexeme_texts(examples, model_name, batch_size, device, revision, partial)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, embeddings=vectors)
    return vectors
