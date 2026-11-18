"""Compute all-mpnet-base-v2 sentence embeddings for every film in train/val/test and write them to data/raw/text_embedding_cache_mpnet.npz.

Requires: pip install -r requirements-embeddings.txt, and access to huggingface.co (the first run downloads the model).
Films already in the cache are skipped.

Usage: python compute_text_embeddings.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config  # noqa: E402
from src.schema import load_split  # noqa: E402
from src.text import get_embeddings  # noqa: E402

for s in ["train", "val", "test"]:
    e = get_embeddings(load_split(config.SPLITS / f"{s}_raw.csv"))
    print(f"{s}: {len(e)} films, embedding coverage {(~np.isnan(e).any(axis=1)).mean():.1%}")
