"""Evidence for the cleaning rules and data-collection choices (main configuration; pre-test films only).

Output (<analysis>/):
    revenue_threshold_val.csv     minimum revenue $1K / $10K / $100K / $1M compared by rolling CV on common films
    revenue_threshold_counts.csv  films per threshold
    placeholder_stats.csv         signs of placeholder revenue values among pre-test films (minimum $1K)
    budget_small_values.csv       budgets below $1,000 and what they look like
    run_length.csv                days from release to the first digital / physical release (TMDB release_dates)
    revenue_history_summary.csv   how much TMDB revenue changed after RUN_COMPLETE_DAYS (validation sample)
    start_year_val.csv            training films from 1980 / 1990 / 2000 onward, rolling CV
    stop_rule_check.csv           films with revenue that the crawler's per-month stop rule missed

Decision rules (fixed before looking at the results):
- Minimum revenue: every candidate threshold is evaluated on the same films, the films that fall into the rolling-CV
  validation windows of all candidates (with a $1M candidate these all have revenue >= $1M). The lowest threshold
  whose RMSLE is not significantly worse than the best one (95% paired bootstrap interval of the difference includes
  0) is chosen: a lower threshold keeps more films and a wider scope. The same comparison on the >= $100K films
  shared by the three lower thresholds is reported as a check.
- Start year: keep 1980 unless a later start year lowers the CV RMSLE with a 95% interval that excludes 0.

Usage: python scripts/data_checks.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_retrieval"))
from build_dataset import build, load_crawl  # noqa: E402
from src import config  # noqa: E402
from src.features import TARGET, build_features, candidate_columns  # noqa: E402
from src.metrics import paired_bootstrap  # noqa: E402
from src.models import folds_for, make_lgb_analysis, pretest, xy  # noqa: E402
from src.schema import LIST_COLS, to_frame  # noqa: E402

warnings.filterwarnings("ignore")
THRESHOLDS = [1_000, 10_000, 100_000, 1_000_000]


def parsed(splits):
    """build() keeps list fields as JSON strings (the CSV format); parse them for feature construction."""
    out = {}
    for s, d in splits.items():
        d = d.copy()
        for c in LIST_COLS:
            d[c] = d[c].map(json.loads)
        out[s] = d.reset_index(drop=True)
    return out


def _fit_pred(X, y, tr, va):
    return make_lgb_analysis().fit(X[tr], y[tr]).predict(X[va])


def oof_frame(sets):
    """Out-of-fold predictions of the analysis model on all rolling-CV windows: tmdb_id, true and predicted nominal revenue."""
    pt = pretest(sets)
    X, y = xy(pt, candidate_columns(sets["train"]))
    folds = folds_for(sets)
    preds = Parallel(n_jobs=len(folds))(delayed(_fit_pred)(X, y, tr, va) for tr, va in folds)
    idx = np.concatenate([va for _, va in folds])
    f = pt["cpi_factor"].values[idx] if config.INFLATION else 1.0
    return pd.DataFrame({"tmdb_id": pt.tmdb_id.values[idx].astype(int),
                         "y_true": np.expm1(y[idx]) / f, "y_pred": np.expm1(np.concatenate(preds)) / f})


def sq_err(d):
    return (np.log1p(d.y_pred) - np.log1p(d.y_true)) ** 2


def revenue_threshold(frame):
    oof, counts = {}, []
    for t in THRESHOLDS:
        splits, log = build(frame, min_revenue=t)
        splits = parsed(splits)
        sets, _ = build_features(splits["train"], splits["val"], splits["test"])
        oof[t] = oof_frame(sets).set_index("tmdb_id")
        counts.append({"min_revenue": t, "n_films": log["n_output"], "n_train": len(splits["train"]),
                       "n_val": len(splits["val"]), "test_start": splits["test"].release_date.min().date()})
        print(f"threshold ${t:,}: {log['n_output']} films, {len(oof[t])} CV-window films", flush=True)
    counts = pd.DataFrame(counts)
    counts.to_csv(config.ANALYSIS / "revenue_threshold_counts.csv", index=False)

    rows = []
    for label, cands in [("common films (all thresholds)", THRESHOLDS),
                         ("films >= $100K common to $1K/$10K/$100K", THRESHOLDS[:3])]:
        ids = sorted(set.intersection(*[set(oof[t].index) for t in cands]))
        sq = {t: sq_err(oof[t].loc[ids]).values for t in cands}
        best = min(cands, key=lambda t: sq[t].mean())
        for t in cands:
            d, lo, hi = paired_bootstrap(sq[best], sq[t]) if t != best else (0.0, 0.0, 0.0)
            rows.append({"population": label, "n_films": len(ids), "min_revenue_of_films": float(oof[t].loc[ids].y_true.min()),
                         "min_revenue": t, "cv_RMSLE": float(np.sqrt(sq[t].mean())),
                         "within_2x": float(np.mean(np.abs(np.log(oof[t].loc[ids].y_pred / oof[t].loc[ids].y_true))
                                                    <= np.log(2))),
                         "delta_vs_best": d, "ci_low": lo, "ci_high": hi, "not_worse_than_best": bool(lo <= 0)})
    res = pd.DataFrame(rows)
    res.to_csv(config.ANALYSIS / "revenue_threshold_val.csv", index=False)
    print("\nMinimum revenue, rolling CV on common films:\n" + res.round(4).to_string(index=False))
    main = res[res.population.str.startswith("common")]
    chosen = int(main[main.not_worse_than_best].min_revenue.min())
    print(f"Decision rule -> minimum revenue ${chosen:,} (configured: ${config.MIN_REVENUE:,})")
    if chosen != config.MIN_REVENUE:
        print("NOTE: the configured MIN_REVENUE differs from the decision rule; update src/config.py")
    return counts


def placeholder_stats(frame):
    """Among pre-test films with revenue >= $1K: share of tiny revenue values by period, most frequent values and
    revenue exactly equal to budget (signs of entries that are not real worldwide grosses)."""
    splits, _ = build(frame, min_revenue=1_000, inflation=False)
    pt = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    pt["period"] = (pt.release_date.dt.year // 5 * 5).astype(str) + "s"
    rows = []
    for per, g in pt.groupby("period"):
        rows.append({"item": "share revenue < $10K", "period": per, "n_films": len(g),
                     "value": float((g.revenue_nominal < 1e4).mean())})
        rows.append({"item": "share revenue < $100K", "period": per, "n_films": len(g),
                     "value": float((g.revenue_nominal < 1e5).mean())})
    top = pt.revenue_nominal.value_counts().head(5)
    rows += [{"item": f"most frequent revenue value #{i + 1}: ${v:,.0f}", "period": "all pre-test", "n_films": len(pt),
              "value": int(c)} for i, (v, c) in enumerate(top.items())]
    eq = pt.budget_nominal.notna() & (pt.budget_nominal == pt.revenue_nominal)
    rows.append({"item": "revenue exactly equal to budget", "period": "all pre-test", "n_films": len(pt),
                 "value": int(eq.sum())})
    rows.append({"item": "revenue exactly equal to budget, revenue < $100K", "period": "all pre-test",
                 "n_films": len(pt), "value": int((eq & (pt.revenue_nominal < 1e5)).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(config.ANALYSIS / "placeholder_stats.csv", index=False)
    print("\nPlaceholder signs among pre-test films (minimum revenue $1K):\n" + out.round(4).to_string(index=False))


def raw_extras(ids):
    """Raw budget and the first digital (type 4) / physical (type 5) release dates for the given TMDB ids."""
    out = {}
    with open(config.CRAWL_JSONL, encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if m["id"] not in ids:
                continue
            dates = {4: [], 5: []}
            for country in (m.get("release_dates") or {}).get("results", []):
                for r in country.get("release_dates", []):
                    if r.get("type") in dates and r.get("release_date"):
                        dates[r["type"]].append(r["release_date"][:10])
            out[m["id"]] = {"budget_raw": m.get("budget") or 0, "digital": min(dates[4], default=None),
                            "physical": min(dates[5], default=None)}
    return pd.DataFrame.from_dict(out, orient="index")


def budget_and_run_length(pt):
    ex = raw_extras(set(pt.tmdb_id.astype(int)))
    d = pt.set_index("tmdb_id").join(ex)

    b = d.budget_raw
    bins = [0, 1, 10, 100, 1_000, 10_000, 100_000, 1e12]
    labels = ["0 (empty)", "1-9", "10-99", "100-999", "1,000-9,999", "10,000-99,999", ">= 100,000"]
    d["budget_bucket"] = pd.cut(b, bins, right=False, labels=labels)
    g = d.groupby("budget_bucket", observed=False)
    bud = pd.DataFrame({"n_films": g.size(), "median_revenue_nominal": g.revenue_nominal.median(),
                        "median_revenue_to_budget": g.apply(lambda x: (x.revenue_nominal / x.budget_raw.replace(0, np.nan)).median())})
    bud.to_csv(config.ANALYSIS / "budget_small_values.csv")
    print("\nRaw budget values among pre-test films:\n" + bud.round(1).to_string())

    rows = []
    rd = d.release_date
    for kind in ["digital", "physical"]:
        days = (pd.to_datetime(d[kind]) - rd).dt.days
        for per, m in [("2010-2016", (rd.dt.year >= 2010) & (rd.dt.year <= 2016)), ("2017 onward (val)", rd.dt.year >= 2017)]:
            x = days[m]
            pos = x[x >= 0]
            rows.append({"release": kind, "films_released": per, "n_films": int(m.sum()),
                         "n_with_date": int(x.notna().sum()), "n_date_before_release": int((x < 0).sum()),
                         "median_days": float(pos.median()), "share_within_90d": float((pos <= 90).mean()),
                         "share_within_180d": float((pos <= 180).mean()), "p90_days": float(pos.quantile(0.9))})
    run = pd.DataFrame(rows)
    run.to_csv(config.ANALYSIS / "run_length.csv", index=False)
    print("\nDays from release to the first digital / physical release (films with a date on or after release):\n"
          + run.round(3).to_string(index=False))


def revenue_history(pretest_ids):
    """TMDB revenue edits during the first 540 days after release (sample drawn by tmdb_crawler.py --revenue-history;
    only films in the current pre-test splits are used). For each cut-off c, compares the last revenue value entered
    by day c with the current value."""
    path = config.RAW / "revenue_history.jsonl"
    if not path.exists():
        print("\nrevenue_history.jsonl not found; skipped")
        return
    h = pd.read_json(path, lines=True)
    h = h[h.id.isin(pretest_ids)]
    rows = []
    for cut in [90, config.RUN_COMPLETE_DAYS, 365]:
        vals = []
        for r in h.itertuples():
            rd = pd.Timestamp(r.release_date)
            ch = [(pd.Timestamp(t[:19]), v) for t, v in r.changes if isinstance(v, (int, float))]
            by_cut = [v for t, v in ch if (t - rd).days <= cut and v > 0]
            vals.append((by_cut[-1] if by_cut else np.nan, r.revenue_now, len(ch)))
        v = pd.DataFrame(vals, columns=["value_at_cut", "revenue_now", "n_edits"])
        has = v.value_at_cut.notna()
        ratio = np.abs(np.log(v.revenue_now[has] / v.value_at_cut[has]))
        rows.append({"cut_off_days": cut, "films_sampled": len(v),
                     "no_revenue_edit_in_540_days": int((v.n_edits == 0).sum()),
                     "with_value_by_cut_off": int(has.sum()),
                     "share_current_within_5pct": float((ratio <= np.log(1.05)).mean()),
                     "share_current_within_2x": float((ratio <= np.log(2)).mean()),
                     "median_abs_log_ratio": float(ratio.median()),
                     "first_value_after_cut_off": int(((~has) & (v.n_edits > 0)).sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(config.ANALYSIS / "revenue_history_summary.csv", index=False)
    print("\nTMDB revenue edits after release (pre-test sample):\n" + summary.round(3).to_string(index=False))


def start_year():
    sets = {s: pd.read_csv(config.FEATURES / f"{s}_features.csv", parse_dates=["release_date"]) for s in ["train", "val"]}
    pt = pretest(sets)
    X, y = xy(pt, candidate_columns(sets["train"]))
    folds = folds_for(sets)
    years = pt.release_date.dt.year.values
    sq = {}
    for s in [1980, 1990, 2000]:
        fs = [(tr[years[tr] >= s], va) for tr, va in folds]
        preds = Parallel(n_jobs=len(fs))(delayed(_fit_pred)(X, y, tr, va) for tr, va in fs)
        idx = np.concatenate([va for _, va in fs])
        sq[s] = (np.concatenate(preds) - y[idx]) ** 2
    rows = []
    for s, v in sq.items():
        d, lo, hi = paired_bootstrap(sq[1980], v) if s != 1980 else (0.0, 0.0, 0.0)
        rows.append({"train_from_year": s, "cv_RMSLE": float(np.sqrt(v.mean())), "delta_vs_1980": d,
                     "ci_low": lo, "ci_high": hi})
    res = pd.DataFrame(rows)
    res.to_csv(config.ANALYSIS / "start_year_val.csv", index=False)
    print("\nTraining start year (history features always use all earlier films):\n" + res.round(4).to_string(index=False))


def stop_rule():
    path = config.RAW / "stop_rule_check.jsonl"
    if not path.exists():
        print("\nstop_rule_check.jsonl not found; skipped")
        return
    d = pd.read_json(path, lines=True)
    rows = []
    for month, g in d.groupby("month"):
        has_rev = g.groupby("page").revenue.apply(lambda r: bool((r > 0).any()))
        stop = int(has_rev[~has_rev].index.min()) if (~has_rev).any() else int(g.page.max())
        after = g[g.page > stop]
        rows.append({"month": month, "pages_walked": int(g.page.max()), "films_walked": len(g),
                     "stop_page": stop, "films_with_revenue": int((g.revenue > 0).sum()),
                     "with_revenue_after_stop_page": int((after.revenue > 0).sum()),
                     "with_revenue_not_in_main_crawl": int(((g.revenue > 0) & ~g.in_main_crawl).sum())})
    res = pd.DataFrame(rows)
    res.to_csv(config.ANALYSIS / "stop_rule_check.csv", index=False)
    print("\nStop-rule check (every page up to 20 walked):\n" + res.to_string(index=False))


def main():
    config.ANALYSIS.mkdir(parents=True, exist_ok=True)
    frame = to_frame(load_crawl())
    revenue_threshold(frame)
    placeholder_stats(frame)
    raw = {s: pd.read_csv(config.SPLITS / f"{s}_raw.csv", parse_dates=["release_date"]) for s in ["train", "val"]}
    pt = pd.concat([raw["train"], raw["val"]], ignore_index=True)
    budget_and_run_length(pt)
    revenue_history(set(pt.tmdb_id.astype(int)))
    start_year()
    stop_rule()


if __name__ == "__main__":
    main()
