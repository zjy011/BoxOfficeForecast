"""Stage 2: pre-release feature engineering.

Principles:
1. Explicit post-release signals (popularity, votes and keywords) are excluded. Other metadata are collected
   snapshots, not independently verified pre-release values; see the generated FEATURES.md limitations.
2. Historical revenue of directors/cast/writers/companies/collections uses only films released on or before
   "target release date - lag_days"; the target film's own revenue and later films' revenue never enter
   its features (verified by leakage_check).
3. One-hot vocabularies (genres, languages, companies) are built from the training split only.
4. Every candidate feature belongs to a group in FEATURE_GROUPS; scripts/feature_analysis.py decides which groups
   are kept, using only pre-test films.
"""
import bisect
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from . import config

ID_COLS = ["imdb_id", "tmdb_id", "title", "release_date", "split", "cpi_factor"]
TARGET = "log_revenue"
POST_RELEASE_COLS = ["popularity", "vote_count", "vote_average", "keywords", "revenue", "revenue_nominal"]
HIST_KINDS = ["director", "cast", "company", "collection", "writer"]

# group -> (columns or column prefix, reason for including the group as a candidate)
FEATURE_GROUPS = {
    "budget": (["log_budget", "budget_missing"],
               "Production scale; proposal 3c. Missing budgets get an explicit indicator."),
    "runtime": (["runtime"], "Longer films are typically larger productions; proposal 3c."),
    "year": (["year"], "Captures trends over time; proposal 3c (release year). Test years lie outside the training "
                       "range, which trees cannot extrapolate, so it must earn its place in validation."),
    "season": (["month", "quarter", "week_of_year", "is_summer", "is_holiday"],
               "Release timing (summer and holiday seasons); proposal 3c (release month). Several redundant encodings "
               "of the same date are candidates; the analysis checks whether month alone suffices."),
    "weekday": (["weekday"], "Wide releases open on Fridays, limited/festival releases on other days; proposal 3c."),
    "genres": (["num_genres", "genre_"], "Genre; proposal 3c."),
    "language": (["lang_", "num_spoken_languages", "spoken_english"],
                 "Original/spoken language determines the reachable markets; proposal 3c (original language)."),
    "country": (["num_countries", "usa_produced"], "Production country is a proxy for distribution reach."),
    "company_count": (["num_companies"], "Number of production companies, a proxy for co-production scale."),
    "company_onehot": (["comp_"], "Identity of the most frequent production companies (major studios); proposal 3c."),
    "text_simple": (["has_tagline", "title_len", "overview_len", "title_changed"],
                    "Simple signals of marketing effort and international distribution (an English title that "
                    "differs from the original title means a translated release)."),
    "homepage": (["has_homepage"], "An official website is a signal of marketing effort; value at collection time."),
    "collection": (["in_collection"], "Franchise films have an existing audience; proposal 3c."),
    "cast_crew_counts": (["cast_num", "crew_num", "num_directors", "num_writers", "num_producers"],
                         "Production size; proposal 3c (number of cast and crew). Values at collection time."),
    "hist_director": (["hist_director_"], "Past revenue of the director's films; proposal 3c."),
    "hist_cast": (["hist_cast_"], "Past revenue of the lead actors' films; proposal 3c."),
    "hist_writer": (["hist_writer_"], "Past revenue of the writers' films."),
    "hist_company": (["hist_company_"], "Past revenue of the production companies' films."),
    "hist_collection": (["hist_collection_"], "Past revenue of earlier films in the same collection."),
}

FEATURE_DOC = {
    "log_budget": "log1p(budget); empty when the budget is missing",
    "budget_missing": "Budget-missing indicator",
    "runtime": "Runtime (minutes)",
    "year / month / weekday / week_of_year / quarter": "Release-date components",
    "is_summer / is_holiday": "Released in May-Aug / released in Nov-Dec",
    "num_genres, genre_<name>": "Number of genres and genre one-hot (vocabulary from the training set)",
    "lang_<code>": "Original-language one-hot (the TOP_LANGUAGES most frequent languages in the training set)",
    "num_spoken_languages / spoken_english": "Number of spoken languages / English among them",
    "num_countries / usa_produced": "Number of production countries / US among them",
    "num_companies": "Number of production companies",
    "comp_<company>": "One-hot for the TOP_COMPANIES most frequent production companies in the training set (when COMPANY_ONEHOT=True)",
    "has_homepage / has_tagline / title_changed": "Has a homepage / has a tagline / English title differs from the original title",
    "title_len / overview_len": "Title length in characters / overview length in words",
    "in_collection": "Belongs to a collection (franchise)",
    "cast_num / crew_num / num_directors / num_producers / num_writers": "Cast/crew counts (TMDB values at collection time)",
    "hist_<entity>_mean": "Mean log revenue of the entity's past films (entity = director/cast/company/collection/writer); averaged over the film's entities",
    "hist_<entity>_max": "Maximum log revenue of the entity's past films",
    "hist_<entity>_count": "Number of the entity's films released before the target film",
}


def default_params():
    return {"top_cast": config.TOP_CAST, "top_companies": config.TOP_COMPANIES,
            "top_languages": config.TOP_LANGUAGES, "lag_days": config.HISTORY_LAG_DAYS,
            "hist_stats": tuple(config.HIST_STATS)}


# ---------------------------------------------------------------- basic features
def basic_features(df, vocab):
    f = pd.DataFrame(index=df.index)
    b = df["budget"]
    f["log_budget"] = np.log1p(b)
    f["budget_missing"] = b.isna().astype(int)
    f["runtime"] = df["runtime"]
    d = df["release_date"]
    f["year"] = d.dt.year
    f["month"] = d.dt.month
    f["weekday"] = d.dt.weekday
    f["week_of_year"] = d.dt.isocalendar().week.astype(int)
    f["quarter"] = d.dt.quarter
    f["is_summer"] = d.dt.month.isin([5, 6, 7, 8]).astype(int)
    f["is_holiday"] = d.dt.month.isin([11, 12]).astype(int)

    f["num_genres"] = df["genres"].map(len)
    for g in vocab["genres"]:
        f[f"genre_{g.replace(' ', '_')}"] = df["genres"].map(lambda gs: int(g in gs))
    for lang in vocab["languages"]:
        f[f"lang_{lang}"] = (df["original_language"] == lang).astype(int)
    f["num_spoken_languages"] = df["spoken_languages"].map(len)
    f["spoken_english"] = df["spoken_languages"].map(lambda s: int("en" in s))
    f["num_countries"] = df["production_countries"].map(len)
    f["usa_produced"] = df["production_countries"].map(lambda s: int("US" in s))
    f["num_companies"] = df["production_companies"].map(len)
    if config.COMPANY_ONEHOT:
        for cid, name in vocab["companies"]:
            slug = "".join(ch if ch.isalnum() else "_" for ch in name)[:30]
            f[f"comp_{slug}_{cid}"] = df["production_companies"].map(
                lambda ps: int(any(isinstance(p, dict) and p.get("id") == cid for p in ps)))
    f["has_homepage"] = df["homepage"].fillna("").str.len().gt(0).astype(int)
    f["has_tagline"] = df["tagline"].fillna("").str.len().gt(0).astype(int)
    f["title_changed"] = (df["title"].fillna("") != df["original_title"].fillna("")).astype(int)
    f["title_len"] = df["title"].fillna("").str.len()
    f["overview_len"] = df["overview"].fillna("").str.split().map(len)
    f["in_collection"] = df["collection_id"].notna().astype(int)
    f["cast_num"] = df["cast_num"]
    f["crew_num"] = df["crew_num"]
    f["num_directors"] = df["directors"].map(len)
    f["num_writers"] = df["writers"].map(len)
    f["num_producers"] = df["producers"].map(len)
    return f


def build_vocab(train, params):
    genres = sorted({g for gs in train["genres"] for g in gs})
    langs = train["original_language"].value_counts().index[: params["top_languages"]].tolist()
    comp = pd.Series([(p["id"], p.get("name") or str(p["id"])) for ps in train["production_companies"] for p in ps
                      if isinstance(p, dict) and p.get("id") is not None]).value_counts()
    return {"genres": genres, "languages": langs, "companies": comp.index[: params["top_companies"]].tolist()}


# ---------------------------------------------------------------- historical-revenue features
def _entities(row, kind, top_cast):
    """Entity keys are TMDB ids (people, companies, collections), so that different people with the same name
    are not merged."""
    if kind == "director":
        es = [p.get("id") for p in row["directors"]]
    elif kind == "cast":
        cast = sorted(row["cast_top"], key=lambda p: p.get("order") if p.get("order") is not None else float("inf"))
        es = [p.get("id") for p in cast[:top_cast]]
    elif kind == "company":
        es = [p.get("id") for p in row["production_companies"]]
    elif kind == "writer":
        es = [p.get("id") for p in row["writers"]]
    elif kind == "collection":
        es = [row["collection_id"]] if pd.notna(row["collection_id"]) else []
    else:
        raise ValueError(kind)
    return list(dict.fromkeys(e for e in es if e is not None))


def history_features(df, pool_mask=None, lag_days=config.HISTORY_LAG_DAYS, top_cast=config.TOP_CAST,
                     stats=tuple(config.HIST_STATS), include_support=False, shrinkage=5.0):
    """Compute past-film revenue features.

    df        : all films (train/val/test combined) with release_date, revenue and people fields.
    pool_mask : which films' revenue may be used as history; None = all (rolling mode: when predicting a film,
                the revenue of every film released at least lag_days before it is treated as known).
    Rule      : film j's revenue may be used for film i iff date_j < date_i,
                date_j <= date_i - lag_days, j is in the pool, and its revenue is finite and non-negative;
                count features use date_j < date_i (only the film's existence must be known, not its revenue).
    stats     : which of "mean" / "max" to output (the count is always output).
    """
    if not isinstance(lag_days, (int, np.integer)) or lag_days < 0:
        raise ValueError("lag_days must be a non-negative integer")
    if not isinstance(top_cast, (int, np.integer)) or top_cast < 1:
        raise ValueError("top_cast must be a positive integer")
    if not set(stats) <= {"mean", "max"}:
        raise ValueError("stats may contain only 'mean' and 'max'")
    if not np.isfinite(shrinkage) or shrinkage < 0:
        raise ValueError("shrinkage must be finite and non-negative")
    if df["release_date"].isna().any():
        raise ValueError("release_date must not contain missing dates")
    if pool_mask is None:
        pool = np.ones(len(df), dtype=bool)
    else:
        if isinstance(pool_mask, pd.Series) and not pool_mask.index.equals(df.index):
            raise ValueError("pool_mask index must match the film index")
        pool = np.asarray(pool_mask)
        if pool.shape != (len(df),) or pool.dtype != np.dtype(bool):
            raise ValueError("pool_mask must contain one boolean per film")
    dates = df["release_date"].values.astype("datetime64[D]").astype(np.int64)
    revenue = df["revenue"].to_numpy(dtype=float)
    # Invalid history revenue must not poison the cumulative sum of every later film.
    usable = pool & np.isfinite(revenue) & (revenue >= 0)
    logrev = np.log1p(np.where(usable, revenue, 0.0))
    # Global prior is time-restricted as well: never a full-dataset revenue average.
    prior_rows = sorted(np.flatnonzero(usable), key=lambda k: dates[k])
    prior_dates = dates[prior_rows]
    prior_sums = np.concatenate([[0.0], np.cumsum(logrev[prior_rows])])
    rows = df[["directors", "cast_top", "production_companies", "writers", "collection_id"]].to_dict("records")
    out = pd.DataFrame(index=df.index)
    for kind in HIST_KINDS:
        ents = [_entities(r, kind, top_cast) for r in rows]
        idx = defaultdict(list)
        for i, es in enumerate(ents):
            for e in es:
                idx[e].append(i)
        table = {}
        for e, ii in idx.items():
            ii = sorted(ii, key=lambda k: dates[k])
            pool_ii = [k for k in ii if usable[k]]
            r_pool = logrev[pool_ii]
            table[e] = (dates[ii], dates[pool_ii], np.concatenate([[0], np.cumsum(r_pool)]),
                        np.maximum.accumulate(r_pool) if len(r_pool) else r_pool)
        means, maxs, counts, support_counts, shrunk = [], [], [], [], []
        for i, es in enumerate(ents):
            t = dates[i]
            m_list, x_list, c_tot, n_total, s_list = [], [], 0, 0, []
            n_prior = min(bisect.bisect_right(prior_dates, t - lag_days), bisect.bisect_left(prior_dates, t))
            prior = prior_sums[n_prior] / n_prior if n_prior else np.nan
            for e in es:
                d_all, d_pool, csum, cmax = table[e]
                c_tot += bisect.bisect_left(d_all, t)                  # films released strictly before the target date
                n = min(bisect.bisect_right(d_pool, t - lag_days),
                        bisect.bisect_left(d_pool, t))                # exclude own/same-day revenue even at lag=0
                if n > 0:
                    m_list.append(csum[n] / n)
                    x_list.append(cmax[n - 1])
                n_total += n
                if n + shrinkage > 0 and np.isfinite(prior):
                    s_list.append((csum[n] + shrinkage * prior) / (n + shrinkage))
            means.append(np.mean(m_list) if m_list else np.nan)
            maxs.append(np.max(x_list) if x_list else np.nan)
            counts.append(c_tot)
            support_counts.append(n_total)
            shrunk.append(np.mean(s_list) if s_list else np.nan)
        if "mean" in stats:
            out[f"hist_{kind}_mean"] = means
        if "max" in stats:
            out[f"hist_{kind}_max"] = maxs
        out[f"hist_{kind}_count"] = counts
        if include_support:
            out[f"hist_{kind}_revenue_count"] = support_counts
            out[f"hist_{kind}_missing"] = (np.asarray(support_counts) == 0).astype(int)
            out[f"hist_{kind}_mean_shrunk"] = shrunk
    return out


# ---------------------------------------------------------------- main entry point
def build_features(train, val, test, history_mode="rolling", params=None, vocabulary_train=None,
                   include_support=False, shrinkage=5.0):
    """Return ({split: feature table}, vocabulary). params overrides default_params() (sensitivity checks)."""
    if history_mode not in {"rolling", "train_only"}:
        raise ValueError("history_mode must be 'rolling' or 'train_only'")
    params = {**default_params(), **(params or {})}
    train, val, test = train.copy(), val.copy(), test.copy()
    train["split"], val["split"], test["split"] = "train", "val", "test"
    allm = pd.concat([train, val, test], ignore_index=True)
    if allm["tmdb_id"].isna().any() or allm["tmdb_id"].duplicated().any():
        raise ValueError("tmdb_id must be present and unique across the three splits; de-duplicate first")
    if vocabulary_train is not None:
        if vocabulary_train.empty or not set(vocabulary_train.tmdb_id) <= set(train.tmdb_id):
            raise ValueError("Vocabulary fit rows must be a nonempty subset of train")
    vocab = build_vocab(train if vocabulary_train is None else vocabulary_train, params)
    base = basic_features(allm, vocab)
    pool = None if history_mode == "rolling" else allm["split"].eq("train")
    hist = history_features(allm, pool_mask=pool, lag_days=params["lag_days"], top_cast=params["top_cast"],
                            stats=params["hist_stats"], include_support=include_support, shrinkage=shrinkage)
    target = pd.DataFrame({TARGET: np.log1p(allm["revenue"]), "revenue": allm["revenue"]})
    feats = pd.concat([allm[ID_COLS], base, hist, target], axis=1)
    return {s: feats[feats["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}, vocab


def candidate_columns(df):
    """All candidate model features of a feature table (everything except ids and the target)."""
    drop = set(ID_COLS + [TARGET] + POST_RELEASE_COLS)
    return [c for c in df.columns if c not in drop and not c.startswith("txt_")]


def group_of(col):
    for g, (members, _) in FEATURE_GROUPS.items():
        for m in members:
            if col == m or (m.endswith("_") and col.startswith(m)):
                return g
    raise KeyError(f"feature {col} belongs to no group")


def groups_of(cols):
    out = {}
    for c in cols:
        out.setdefault(group_of(c), []).append(c)
    return out


SELECTION_FILE = "selected_features.json"


def feature_columns(df):
    """Tabular features used by the models: the columns selected by scripts/feature_analysis.py when
    config.FEATURE_SELECTION is on (main configuration), otherwise all candidates (controlled experiments)."""
    cand = candidate_columns(df)
    if not config.FEATURE_SELECTION:
        return cand
    f = config.FEATURES / SELECTION_FILE
    if not f.exists():
        raise SystemExit(f"{f.relative_to(config.ROOT)} not found: run scripts/feature_analysis.py first "
                         "(or set BOF_FEATURE_SELECTION=0)")
    sel = json.loads(f.read_text())["columns"]
    missing = [c for c in sel if c not in cand]
    assert not missing, f"selected features not in the feature table: {missing}"
    return sel


def leakage_check(allm, n_cutoffs=5, seed=config.SEED, lag_days=config.HISTORY_LAG_DAYS):
    """Perturbation test: for n_cutoffs cutoff dates c (release-date quantiles evenly spaced from 30% to 95%),
    replace the revenue of every film with date > c - lag by random values and recompute the history features;
    the features of all films with date <= c must be unchanged. This covers both "no own revenue" (films with
    c - lag < date <= c are themselves perturbed) and "no future revenue". Returns one row per cutoff."""
    rng = np.random.default_rng(seed)
    base = history_features(allm, lag_days=lag_days)
    dates = allm["release_date"]
    results = []
    for q in np.linspace(0.3, 0.95, n_cutoffs):
        c = dates.quantile(q)
        pert = allm.copy()
        m = dates > c - pd.Timedelta(days=lag_days)
        pert.loc[m, "revenue"] = rng.uniform(1e3, 3e9, m.sum())
        new = history_features(pert, lag_days=lag_days)
        keep = dates <= c
        same = np.allclose(base[keep].fillna(-1).values, new[keep].fillna(-1).values)
        changed_later = not np.allclose(base[~keep].fillna(-1).values, new[~keep].fillna(-1).values)
        results.append({"cutoff": c.date(), "n_perturbed": int(m.sum()), "n_checked": int(keep.sum()),
                        "features_unchanged": bool(same), "later_features_changed": bool(changed_later)})
    return pd.DataFrame(results)
