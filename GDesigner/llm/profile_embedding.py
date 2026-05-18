import hashlib
import os
import warnings

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


_MODEL = None
_WARNED_FALLBACK = False
_EMBEDDING_SIZE = 384


def _fallback_embedding(sentence: str):
    digest = hashlib.sha256(sentence.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=_EMBEDDING_SIZE).astype(np.float32)
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def get_sentence_embedding(sentence):
    global _MODEL, _WARNED_FALLBACK

    model_name = os.getenv("GDESIGNER_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    if SentenceTransformer is None:
        if not _WARNED_FALLBACK:
            warnings.warn("sentence-transformers is unavailable; using deterministic fallback embeddings.")
            _WARNED_FALLBACK = True
        return _fallback_embedding(sentence)

    if _MODEL is None:
        try:
            _MODEL = SentenceTransformer(model_name)
        except Exception as exc:
            if not _WARNED_FALLBACK:
                warnings.warn(f"Could not load embedding model {model_name!r}: {exc}. Using fallback embeddings.")
                _WARNED_FALLBACK = True
            return _fallback_embedding(sentence)

    return _MODEL.encode(sentence)
