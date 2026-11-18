"""Text representation of title + tagline + overview (the three text fields in proposal 3c).

1. all-mpnet-base-v2 sentence embeddings (768-d), computed with sentence-transformers. Input string:
   "title:tagline:overview", with "No title" / "No tagline" / "No overview" for empty fields so that every film has
   the same three-part structure (27.1% of the 13,379 films in data/splits have no tagline). Vectors are L2-normalized and cached in
   data/raw/text_embedding_cache_mpnet.npz (key = imdb_id, or "tmdb:<id>" when there is no imdb_id). The pretrained
   model was not trained on revenue, so the embeddings carry no label leakage. all-mpnet-base-v2 was chosen because
   the sentence-transformers documentation ("Pretrained Models") lists it as the general-purpose model with the best
   quality, and at 110M parameters it runs on a laptop CPU; whether it beats a representation without a pretrained
   model is tested empirically (controlled experiments r0_baseline vs r1_mpnet).
2. TF-IDF + TruncatedSVD (fitted on the training set only): a representation without a pretrained model, used by the
   controlled experiment r0_baseline to measure what the sentence embeddings add.
"""
import numpy as np
import pandas as pd

from . import config

CACHE = config.RAW / "text_embedding_cache_mpnet.npz"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


def text_input(df):
    t = df["title"].fillna("").replace("", "No title")
    g = df["tagline"].fillna("").replace("", "No tagline")
    o = df["overview"].fillna("").replace("", "No overview")
    return (t + ":" + g + ":" + o).tolist()


def _l2(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def load_cache():
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return dict(zip(z["ids"].tolist(), z["emb"]))
    return {}


def save_cache(cache):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    ids = list(cache)
    np.savez_compressed(CACHE, ids=np.array(ids, dtype=object), emb=np.vstack([cache[i] for i in ids]))


def _keys(df):
    """Cache key: imdb_id when available, otherwise "tmdb:<id>"."""
    out = []
    for imdb, tmdb in zip(df["imdb_id"], df["tmdb_id"]):
        if isinstance(imdb, str) and imdb.startswith("tt"):
            out.append(imdb)
        elif pd.notna(tmdb):
            out.append(f"tmdb:{int(tmdb)}")
        else:
            out.append(None)
    return out


def get_embeddings(df, compute_missing=True, model_name=MODEL_NAME):
    """Return an (n, 768) array; films without a cached vector are embedded (needs sentence-transformers) or set to NaN."""
    cache = load_cache()
    keys = _keys(df)
    missing = [i for i, k in enumerate(keys) if k is not None and k not in cache]
    if missing and compute_missing:
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
            texts = text_input(df.iloc[missing])
            new = _l2(model.encode(texts, batch_size=64, show_progress_bar=True).astype(np.float32))
            for k, i in enumerate(missing):
                cache[keys[i]] = new[k]
            save_cache(cache)
        except Exception as ex:  # no network access or package not installed
            print(f"[text] {len(missing)} films have no cached vector and it cannot be computed "
                  f"({type(ex).__name__}); set to NaN")
    dim = len(next(iter(cache.values()))) if cache else 768
    out = np.full((len(df), dim), np.nan, dtype=np.float32)
    for i, k in enumerate(keys):
        if k in cache:
            out[i] = cache[k]
    return out


def tfidf_svd(raw, n_components=256, seed=config.SEED):
    """TF-IDF (1-2 grams) + TruncatedSVD, fitted on the training set only."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    txt = {s: [t.replace(":", " ") for t in text_input(d)] for s, d in raw.items()}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True,
                          stop_words="english")
    Xtr = vec.fit_transform(txt["train"])
    svd = TruncatedSVD(n_components=n_components, random_state=seed).fit(Xtr)
    return {s: _l2(svd.transform(vec.transform(t)).astype(np.float32)) for s, t in txt.items()}


def get_text_features(raw, mode=None):
    """mode: "mpnet" | "tfidf" (default: config.TEXT_MODE).
    Returns ({split: matrix}, method name, {split: embedding coverage})."""
    mode = mode or config.TEXT_MODE
    if mode == "tfidf":
        return tfidf_svd(raw), "tfidf-svd-256", {}
    emb = {s: get_embeddings(d) for s, d in raw.items()}
    cov = {s: float((~np.isnan(e).any(axis=1)).mean()) for s, e in emb.items()}
    mu = np.nanmean(emb["train"], axis=0)
    return {s: np.where(np.isnan(e), mu, e) for s, e in emb.items()}, "all-mpnet-base-v2", cov
