"""Stage 1: crawled TMDB records -> flat schema -> cleaning -> de-duplication -> inflation conversion -> chronological 70/15/15 split.

Outputs (under config.DATA_OUT):
    splits/train_raw.csv, val_raw.csv, test_raw.csv   cleaned data
    cleaning_log.json                                rows removed by each rule
    DATA.md                                          data description (generated)

Usage:
    python data_retrieval/build_dataset.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.schema import COLUMNS, normalize_record, to_frame  # noqa: E402


def load_crawl(path=config.CRAWL_JSONL):
    """Read the crawler's JSONL file; the collection date of each record is its snapshot date."""
    recs = []
    if not Path(path).exists():
        return recs
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            rec = normalize_record(m, (m.get("_crawled_at") or "")[:10])
            rec["release_date"] = pd.to_datetime(m.get("release_date"), errors="coerce")
            recs.append(rec)
    return recs


def clean(df, min_revenue=None):
    min_revenue = config.MIN_REVENUE if min_revenue is None else min_revenue
    log = {"n_input": int(len(df)),
           "snapshot_dates": sorted(df["snapshot_date"].dropna().astype(str).unique().tolist())}

    def drop(mask, name):
        log[name] = int(mask.sum())
        return df[~mask].copy()

    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"], errors="coerce")
    df = drop(df["release_date"].isna(), "drop_missing_release_date")
    df = drop(df["release_date"].dt.year < config.START_YEAR, f"drop_released_before_{config.START_YEAR}")
    df = drop(df["status"].ne("Released") & df["status"].ne(""), "drop_status_not_released")
    df = drop(~(df["revenue"] >= min_revenue), f"drop_revenue_lt_{min_revenue}")
    run_end = df["release_date"] + pd.Timedelta(days=config.RUN_COMPLETE_DAYS)
    df = drop(run_end > df["snapshot_date"], f"drop_released_within_{config.RUN_COMPLETE_DAYS}d_of_snapshot")

    # de-duplication: if a film was collected more than once, keep the most recent record
    df = df.sort_values("snapshot_date", ascending=False)
    has_imdb = df["imdb_id"].fillna("").str.startswith("tt")
    df = drop(has_imdb & df.duplicated("imdb_id", keep="first"), "drop_duplicate_imdb_id")
    df = drop(df["tmdb_id"].notna() & df.duplicated("tmdb_id", keep="first"), "drop_duplicate_tmdb_id")
    key = df["title"].str.lower().str.strip() + "|" + df["release_date"].dt.strftime("%Y-%m-%d")
    df = drop(key.duplicated(keep="first"), "drop_duplicate_title_date")

    # corrections that keep the row and set the value to missing
    bad_budget = ~(df["budget"] >= config.MIN_BUDGET)
    log[f"budget_lt_{config.MIN_BUDGET}_set_missing"] = int(bad_budget.sum())
    df.loc[bad_budget, "budget"] = np.nan
    bad_rt = ~(df["runtime"] > 0)
    log["runtime_le_0_set_missing"] = int(bad_rt.sum())
    df.loc[bad_rt, "runtime"] = np.nan

    log["n_output"] = int(len(df))
    return df, log


def add_cpi(df, inflation=None):
    """cpi_factor = CPI(CPI_REF) / CPI(release month); release months beyond the CPI data use the last month.
    Nominal values are always kept in revenue_nominal / budget_nominal; with inflation=True, revenue / budget become real values."""
    inflation = config.INFLATION if inflation is None else inflation
    df["revenue_nominal"] = df["revenue"]
    df["budget_nominal"] = df["budget"]
    if not config.CPI_CSV.exists():
        if inflation:
            raise SystemExit(f"INFLATION=True but {config.CPI_CSV.relative_to(config.ROOT)} is missing")
        df["cpi_factor"] = 1.0
        return df
    cpi = pd.read_csv(config.CPI_CSV, parse_dates=["observation_date"]).set_index("observation_date")["CPIAUCSL"]
    # one month is empty in the FRED series (2025-10); interpolate linearly on the log scale from neighboring months
    cpi = np.exp(np.log(pd.to_numeric(cpi, errors="coerce")).interpolate())
    ref = float(cpi.loc[pd.Timestamp(config.CPI_REF)])
    month = df["release_date"].dt.to_period("M").dt.to_timestamp()
    month = month.clip(upper=cpi.index.max(), lower=cpi.index.min())
    df["cpi_factor"] = ref / cpi.reindex(month).values
    if inflation:
        df["revenue"] = df["revenue_nominal"] * df["cpi_factor"]
        df["budget"] = df["budget_nominal"] * df["cpi_factor"]
    return df


def chrono_split(df, fractions=config.SPLIT_FRACTIONS):
    df = df.sort_values(["release_date", "tmdb_id"]).reset_index(drop=True)
    n = len(df)
    n_tr = int(round(fractions[0] * n))
    n_va = int(round(fractions[1] * n))
    return df.iloc[:n_tr].copy(), df.iloc[n_tr:n_tr + n_va].copy(), df.iloc[n_tr + n_va:].copy()


def build(frame, min_revenue=None, inflation=None):
    """frame: output of to_frame(load_crawl()). Returns ({split: DataFrame}, cleaning log)."""
    df, log = clean(frame.copy(), min_revenue)
    df = add_cpi(df, inflation)
    tr, va, te = chrono_split(df)
    return {"train": tr, "val": va, "test": te}, log


def describe(d):
    return {
        "n": int(len(d)),
        "date_min": d["release_date"].min().strftime("%Y-%m-%d"),
        "date_max": d["release_date"].max().strftime("%Y-%m-%d"),
        "revenue_median": float(d["revenue_nominal"].median()),
        "budget_missing_rate": round(float(d["budget_nominal"].isna().mean()), 4),
    }


def write_data_md(log, stats, path):
    L = ["# Data description\n",
         "Generated by `data_retrieval/build_dataset.py`\n",
         "## Source\n",
         "All records were collected from the TMDB API by `data_retrieval/tmdb_crawler.py` "
         f"(snapshot dates: {', '.join(log['snapshot_dates'])}).\n",
         "## Inclusion rules and counts\n",
         "Applied in this order; each number is the count of rows removed (or set to missing) by that step:\n",
         "| Rule | Rows |\n|---|---|"]
    for k, v in log.items():
        if k.startswith(("drop_", "budget_", "runtime_")):
            L.append(f"| `{k}` | {v} |")
    L.append(f"\nInput {log['n_input']} rows -> output {log['n_output']} rows.\n")
    L.append(f"Configuration of this build: {log.get('config')}\n")
    L.append("Meaning of the rules (evidence for each threshold is in the README section \"Data checks\"):")
    L.append(f"- Films released before {config.START_YEAR} are outside the crawl range.")
    L.append(f"- Films with nominal revenue below ${config.MIN_REVENUE:,} are removed.")
    L.append(f"- Films released less than {config.RUN_COMPLETE_DAYS} days before the snapshot are removed, because their "
             "theatrical run may not be finished and their revenue may still change.")
    L.append("- De-duplication order: imdb_id -> tmdb_id -> (title, release date); the most recent record is kept.")
    L.append(f"- Budgets below ${config.MIN_BUDGET:,} are set to missing (the row is kept); runtime <= 0 is also set to missing.")
    L.append(f"- Revenue and budget thresholds use nominal dollars. `cpi_factor` = CPI({config.CPI_REF}) / CPI(release month), "
             "from FRED CPIAUCSL (2025-10 is empty in FRED and is interpolated on the log scale from the neighboring months). "
             "When INFLATION=True, `revenue` and `budget` are real values (nominal x cpi_factor); nominal values are kept "
             "in `revenue_nominal` and `budget_nominal`.\n")
    L.append("## Chronological split (sorted by release date, 70/15/15)\n")
    L.append("| Split | Rows | First release | Last release | Median revenue (nominal USD) | Budget missing |\n"
             "|---|---|---|---|---|---|")
    for name, st in stats.items():
        L.append(f"| {name} | {st['n']} | {st['date_min']} | {st['date_max']} | {st['revenue_median']:,.0f} | "
                 f"{st['budget_missing_rate']:.1%} |")
    L.append("\n## Columns\n")
    L.append("| Column | Meaning |\n|---|---|")
    for k, v in COLUMNS.items():
        L.append(f"| `{k}` | {v} |")
    L.append("\n## Known limitations\n")
    L.append("- Budget, revenue and credits are the TMDB values at collection time. The movie-details endpoint does not "
             "return when a field was entered; `tmdb_crawler.py --budget-history`, `--credit-history` and "
             "`--revenue-history` retrieve the edit histories of the budget, of cast/crew/homepage and of revenue as "
             "partial evidence (README, extensions E6 and E7, and data checks).")
    L.append("- Revenue is worldwide gross in US dollars as recorded on TMDB. The inflation adjustment uses the US CPI of "
             "the release month, although part of the gross was earned abroad in other currencies and over several months.")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    recs = load_crawl()
    if not recs:
        raise SystemExit("No data: run data_retrieval/tmdb_crawler.py first")
    splits, log = build(to_frame(recs))
    log["config"] = {"MIN_REVENUE": config.MIN_REVENUE, "INFLATION": config.INFLATION, "CPI_REF": config.CPI_REF,
                     "RUN": config.RUN}
    config.SPLITS.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, d in splits.items():
        d.to_csv(config.SPLITS / f"{name}_raw.csv", index=False)
        stats[name] = describe(d)
    log["splits"] = stats
    config.DATA_OUT.mkdir(parents=True, exist_ok=True)
    (config.DATA_OUT / "cleaning_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
    write_data_md(log, stats, config.DATA_OUT / "DATA.md")
    print(json.dumps(log, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
