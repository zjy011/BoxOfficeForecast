"""Data schema: conversion of one TMDB movie-details JSON record (as written by data_retrieval/tmdb_crawler.py)
into a flat row. List-valued fields are stored as JSON strings so that they survive CSV round trips.
"""
import json

import numpy as np
import pandas as pd

# Columns and their meaning (also written to data/DATA.md)
COLUMNS = {
    "tmdb_id": "TMDB movie id",
    "imdb_id": "IMDb id (empty when TMDB has none)",
    "title": "English title",
    "original_title": "Original title",
    "release_date": "Primary release date YYYY-MM-DD",
    "budget": "Production budget (USD; CPI_REF-month dollars when INFLATION=True; set to empty when the nominal value < MIN_BUDGET)",
    "revenue": "Worldwide gross revenue (USD; CPI_REF-month dollars when INFLATION=True) - prediction target",
    "runtime": "Runtime (minutes)",
    "original_language": "Original language, ISO 639-1",
    "genres": "List of genre names",
    "production_companies": "Production companies [{id,name}]",
    "production_countries": "Production countries, ISO 3166-1 codes",
    "spoken_languages": "Spoken languages, ISO 639-1 codes",
    "collection_id": "Collection (franchise) id; empty if none",
    "collection_name": "Collection (franchise) name",
    "cast_top": "First 15 cast members by billing order [{id,name,order}]",
    "cast_num": "Total number of cast members (value at collection time)",
    "directors": "Directors [{id,name}]",
    "writers": "Writers [{id,name}] (job in Screenplay/Writer/Story/Novel, etc.)",
    "producers": "Producers [{id,name}] (job in Producer/Executive Producer)",
    "crew_num": "Total number of crew members (value at collection time)",
    "homepage": "Official homepage URL",
    "tagline": "Tagline",
    "overview": "Plot overview",
    "keywords": "TMDB keywords (users can add them after release; not used as features)",
    "popularity": "TMDB popularity at collection time (reflects post-release activity; not used as a feature)",
    "vote_count": "TMDB vote count (post-release data; not used as a feature)",
    "vote_average": "TMDB average rating (post-release data; not used as a feature)",
    "status": "TMDB status",
    "snapshot_date": "Collection date of this record (used to decide whether the theatrical run is complete)",
    "revenue_nominal": "Worldwide gross revenue (nominal USD, not inflation-adjusted)",
    "budget_nominal": "Production budget (nominal USD)",
    "cpi_factor": "CPI(CPI_REF) / CPI(release month); real value = nominal value x cpi_factor",
}

WRITER_JOBS = {"Screenplay", "Writer", "Story", "Novel", "Author", "Characters", "Original Story"}
PRODUCER_JOBS = {"Producer", "Executive Producer"}


def _list(x):
    """TMDB list fields are JSON arrays; a missing field becomes an empty list."""
    return x if isinstance(x, list) else []


def _ids_names(items):
    return [{"id": d.get("id"), "name": d.get("name")} for d in items if isinstance(d, dict)]


def _clean_str(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return str(x).strip()


def _num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def normalize_record(rec, snapshot_date):
    """Convert one TMDB movie-details record (dict, with append_to_response=credits,keywords,external_ids)
    into a row of the schema (dict)."""
    credits = rec.get("credits") or {}
    cast = [c for c in _list(credits.get("cast")) if isinstance(c, dict)]
    crew = [c for c in _list(credits.get("crew")) if isinstance(c, dict)]
    coll = rec.get("belongs_to_collection") or {}
    kw = (rec.get("keywords") or {}).get("keywords", [])
    cast_sorted = sorted(cast, key=lambda c: c.get("order", 999))
    return {
        "tmdb_id": rec.get("id"),
        "imdb_id": _clean_str(rec.get("imdb_id") or (rec.get("external_ids") or {}).get("imdb_id")),
        "title": _clean_str(rec.get("title")),
        "original_title": _clean_str(rec.get("original_title")),
        "release_date": rec.get("release_date"),
        "budget": _num(rec.get("budget")),
        "revenue": _num(rec.get("revenue")),
        "runtime": _num(rec.get("runtime")),
        "original_language": _clean_str(rec.get("original_language")),
        "genres": [g.get("name") for g in _list(rec.get("genres")) if isinstance(g, dict)],
        "production_companies": _ids_names(_list(rec.get("production_companies"))),
        "production_countries": [c.get("iso_3166_1") for c in _list(rec.get("production_countries"))
                                 if isinstance(c, dict)],
        "spoken_languages": [c.get("iso_639_1") for c in _list(rec.get("spoken_languages")) if isinstance(c, dict)],
        "collection_id": coll.get("id"),
        "collection_name": coll.get("name", "") or "",
        "cast_top": [{"id": c.get("id"), "name": c.get("name"), "order": c.get("order")} for c in cast_sorted[:15]],
        "cast_num": len(cast),
        "directors": _ids_names([c for c in crew if c.get("job") == "Director"]),
        "writers": _ids_names([c for c in crew if c.get("job") in WRITER_JOBS]),
        "producers": _ids_names([c for c in crew if c.get("job") in PRODUCER_JOBS]),
        "crew_num": len(crew),
        "homepage": _clean_str(rec.get("homepage")),
        "tagline": _clean_str(rec.get("tagline")),
        "overview": _clean_str(rec.get("overview")),
        "keywords": [k.get("name") for k in _list(kw) if isinstance(k, dict)],
        "popularity": _num(rec.get("popularity")),
        "vote_count": _num(rec.get("vote_count")),
        "vote_average": _num(rec.get("vote_average")),
        "status": _clean_str(rec.get("status")),
        "snapshot_date": snapshot_date,
    }


LIST_COLS = ["genres", "production_companies", "production_countries", "spoken_languages",
             "cast_top", "directors", "writers", "producers", "keywords"]


def to_frame(records):
    df = pd.DataFrame(records, columns=[c for c in COLUMNS if c not in ("revenue_nominal", "budget_nominal",
                                                                         "cpi_factor")])
    for c in LIST_COLS:
        df[c] = df[c].map(lambda v: json.dumps(v, ensure_ascii=False))
    return df


def load_split(path):
    """Read a split CSV and parse list fields back into Python objects."""
    df = pd.read_csv(path, low_memory=False, parse_dates=["release_date", "snapshot_date"])
    for c in LIST_COLS:
        df[c] = df[c].map(lambda s: json.loads(s) if isinstance(s, str) and s else [])
    return df
