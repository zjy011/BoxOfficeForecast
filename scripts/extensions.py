"""Extension experiments E1-E7 (run after feature_engineering.py, feature_analysis.py, tabular_models.py and
text_and_knn.py; main configuration only).

| ID | Experiment | Question addressed |
|----|------------|--------------------|
| E1 | Conformalized Quantile Regression (CQR) | raw quantile intervals under-cover on held-out data |
| E2 | Ablation with the tuned hyperparameters | text ablation requested in the feedback; re-check of the feature groups |
| E3 | Leakage contrast: popularity/votes and "all-time" entity means | how much metrics are inflated without the pre-release restriction |
| E4 | History features: rolling vs. training films only | effect of using earlier val/test films' revenue in history features |
| E5 | Error analysis by revenue range, budget availability, release year | where the errors come from |
| E6 | Pre-release availability of budgets | feedback yellow flag: was the budget public before release? |
| E7 | Pre-release availability of cast, crew and homepage | other features whose values were taken at collection time |

E2-E4 and E6 reuse the lgbm_tabular hyperparameters selected by rolling CV (no re-tuning). Val numbers come from
models fitted on the training split, test numbers from models refitted on train+val; all in nominal dollars.

Usage: python scripts/extensions.py
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate  # noqa: E402
from src import config  # noqa: E402
from src.features import build_features, feature_columns, groups_of  # noqa: E402
from src.metrics import rmsle, summarize, within_factor  # noqa: E402
from src.models import LGB_BASE, load_feature_sets, pretest, run_quantile, to_nominal, xy  # noqa: E402
from src.schema import load_split  # noqa: E402

warnings.filterwarnings("ignore")


def show(title, df, fmt=None):
    out = df.copy()
    for col, f in (fmt or {}).items():
        if col in out:
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else f.format(v))
    print(f"\n{title}:\n{out.to_string()}")


def main():
    sets = load_feature_sets()
    config.FIG.mkdir(parents=True, exist_ok=True)
    txt = {s: pd.read_csv(config.FEATURES / f"{s}_text.csv") for s in sets}
    for s in sets:
        assert (txt[s].tmdb_id.values == sets[s].tmdb_id.values).all()
        sets[s] = pd.concat([sets[s], txt[s].drop(columns="tmdb_id")], axis=1)
    TXT = [c for c in sets["train"] if c.startswith("txt_")]
    TAB = feature_columns(sets["train"])
    meta_tab = json.loads((config.PRED / "lgbm_tabular.json").read_text())
    meta_txt = json.loads((config.PRED / "lgbm_tabular_text.json").read_text())
    P_TAB, P_TXT = meta_tab["params"], meta_txt["params"]
    metric_fmt = {"val_RMSLE": "{:.3f}", "test_RMSLE": "{:.3f}", "test_within_2x": "{:.1%}"}

    def fit_eval(cols, params=P_TAB, S=None):
        S = S or sets
        tr, va, te = S["train"], S["val"], S["test"]
        m = LGBMRegressor(**LGB_BASE, **params).fit(*xy(tr, cols))
        pva = to_nominal(va, np.expm1(m.predict(xy(va, cols)[0])))
        m2 = LGBMRegressor(**LGB_BASE, **params).fit(*xy(pretest(S), cols))
        pte = to_nominal(te, np.expm1(m2.predict(xy(te, cols)[0])))
        yva, yte = to_nominal(va, va.revenue), to_nominal(te, te.revenue)
        return {"n_features": len(cols), "val_RMSLE": rmsle(yva, pva), "test_RMSLE": rmsle(yte, pte),
                "test_within_2x": within_factor(yte, pte)}

    # ---------------- E1. CQR-calibrated quantile intervals
    # Train-only quantile models give scores E = max(lo - y, y - hi) on val; q = their (n+1)*0.8-th order statistic;
    # test intervals become [lo - q, hi + q] on the log scale. Saved to <predictions>/ for evaluate.py.
    make_q = lambda alpha, **p: LGBMRegressor(objective="quantile", alpha=alpha, **LGB_BASE, **p)  # noqa: E731
    run_quantile("lgbm_quantile_tabular_cqr", make_q, P_TAB, sets, TAB, group="tabular", cqr=True)
    run_quantile("lgbm_quantile_tabular_text_cqr", make_q, P_TXT, sets, TAB + TXT, group="tabular+text", cqr=True,
                 extra_meta={"text_method": meta_txt.get("text_method", ""), "pca_k": meta_txt.get("pca_k")})
    rows = {}
    for name in ["lgbm_quantile_tabular", "lgbm_quantile_tabular_cqr",
                 "lgbm_quantile_tabular_text", "lgbm_quantile_tabular_text_cqr"]:
        d = pd.read_csv(config.PRED / f"{name}.csv").query("split == 'test'")
        rows[name] = summarize(d.y_true, d.y_pred, d.lo, d.hi)
    show("E1. Quantile intervals with and without CQR (test)", pd.DataFrame(rows).T.round(3))

    # ---------------- E2. Ablation with the tuned hyperparameters (selected feature groups)
    groups = groups_of(TAB)
    HIST = [c for c in TAB if c.startswith("hist_")]
    abl = {"selected tabular features (reference)": (TAB, P_TAB),
           f"+ text (PCA k={meta_txt.get('pca_k')})": (TAB + TXT, P_TXT)}
    for g, cs in groups.items():
        abl[f"- {g}"] = ([c for c in TAB if c not in cs], P_TAB)
    if len({g for g in groups if g.startswith("hist_")}) > 1:
        abl["- all historical revenue groups"] = ([c for c in TAB if c not in HIST], P_TAB)
    if "budget" in groups:
        abl["- all historical revenue - budget"] = ([c for c in TAB if c not in HIST + groups["budget"]], P_TAB)
    ablation = pd.DataFrame({k: fit_eval(c, p) for k, (c, p) in abl.items()}).T
    ablation.to_csv(config.OUTPUTS / "ablation.csv")
    show("E2. Ablation", ablation, metric_fmt)

    # ---------------- E3. Leakage contrast (features that violate the pre-release requirement; not used elsewhere)
    # - popularity, vote_count, vote_average: TMDB values at collection time;
    # - "all-time" entity means over the whole dataset, including later films and the film itself.
    raw = {s: load_split(config.SPLITS / f"{s}_raw.csv") for s in sets}
    allm = pd.concat([raw[s].assign(split=s) for s in sets], ignore_index=True)
    allm["lr"] = np.log1p(allm.revenue)

    def id_list(col, k=None):
        return allm[col].map(lambda L: [p["id"] for p in (L[:k] if k else L) if isinstance(p, dict) and p.get("id")])
    ent = {"director": id_list("directors"), "cast": id_list("cast_top", config.TOP_CAST),
           "company": id_list("production_companies"),
           "collection": allm.collection_id.map(lambda c: [c] if pd.notna(c) else [])}
    leak = pd.DataFrame(index=allm.index)
    for k, lists in ent.items():
        ex = pd.DataFrame({"e": lists, "lr": allm.lr}).explode("e").dropna()
        means = ex.groupby("e").lr.mean()
        leak[f"leak_{k}_mean"] = lists.map(lambda L: np.mean([means[e] for e in L]) if L else np.nan)
    leak["popularity"] = np.log1p(allm.popularity)
    leak["vote_count"] = np.log1p(allm.vote_count)
    leak["vote_average"] = allm.vote_average
    L = {s: pd.concat([sets[s], leak[allm.split == s].reset_index(drop=True)], axis=1) for s in sets}
    no_hist = [c for c in TAB if not c.startswith("hist_")]
    leak_tab = pd.DataFrame({
        "pre-release features (reported)": fit_eval(TAB, S=L),
        "+ popularity/votes": fit_eval(TAB + ["popularity", "vote_count", "vote_average"], S=L),
        "history replaced by all-time means": fit_eval(no_hist + [c for c in leak if c.startswith("leak_")], S=L),
        "both": fit_eval(no_hist + list(leak.columns), S=L),
    }).T
    leak_tab.to_csv(config.OUTPUTS / "leakage_contrast.csv")
    show("E3. Leakage contrast", leak_tab, metric_fmt)

    # ---------------- E4. History features: rolling vs. training films only
    fz, _ = build_features(raw["train"], raw["val"], raw["test"], history_mode="train_only")
    hist_mode = pd.DataFrame({"rolling": fit_eval(TAB), "train_only": fit_eval(TAB, S=fz)}).T
    hist_mode.to_csv(config.OUTPUTS / "history_mode.csv")
    show("E4. History mode", hist_mode, metric_fmt)

    # ---------------- E5. Error analysis (the LightGBM variant selected by CV, test)
    # mean_log_ratio = mean of log(predicted / actual); positive = over-prediction (+1.0 is about 2.7x too high).
    best_name = "lgbm_tabular_text" if meta_txt.get("text_selected_by_cv") else "lgbm_tabular"
    print(f"\nE5 analyses {best_name} (text selected by CV: {meta_txt.get('text_selected_by_cv')})")
    preds = pd.read_csv(config.PRED / f"{best_name}.csv", parse_dates=["release_date"])

    def frame(split):
        d = preds.query("split == @split").reset_index(drop=True)
        ref = sets[split]
        assert (d.tmdb_id.values == ref.tmdb_id.values).all()
        d["log_err"] = np.log1p(d.y_pred) - np.log1p(d.y_true)
        d["log_ratio"] = np.log(d.y_pred / d.y_true)
        d["log_true"] = np.log1p(d.y_true)
        d["revenue_bucket"] = pd.cut(d.y_true, [0, 1e5, 1e6, 1e7, 1e8, 1e11], right=False,
                                     labels=["<$100K", "$100K-1M", "$1M-10M", "$10M-100M", ">=$100M"])
        d["budget"] = np.where(ref.budget_missing == 1, "budget missing", "budget known")
        d["year"] = d.release_date.dt.year
        return d
    d = frame("test")

    def grp(df, col):
        g = df.groupby(col, observed=True)
        return pd.DataFrame({"n": g.size(), "RMSLE": g.log_err.apply(lambda e: np.sqrt(np.mean(e ** 2))),
                             "within_2x": g.log_ratio.apply(lambda r: np.mean(np.abs(r) <= np.log(2))),
                             "mean_log_ratio": g.log_ratio.mean(),
                             "share_of_squared_error": g.log_err.apply(lambda e: (e ** 2).sum()) / (df.log_err ** 2).sum()})
    err = pd.concat({"revenue_bucket": grp(d, "revenue_bucket"), "budget": grp(d, "budget"), "year": grp(d, "year")})
    err.to_csv(config.OUTPUTS / "error_analysis.csv")
    show("E5. Error analysis", err, {"RMSLE": "{:.3f}", "within_2x": "{:.1%}", "mean_log_ratio": "{:+.2f}",
                                     "share_of_squared_error": "{:.1%}"})

    # Why can films without a budget have a lower RMSLE than films with one? Compare the spread of the target and
    # the error relative to a constant prediction within each group (val and test).
    rows = []
    for split in ["val", "test"]:
        ds = frame(split)
        for b, g in ds.groupby("budget"):
            mse = float(np.mean(g.log_err ** 2))
            var = float(g.log_true.var(ddof=0))
            rows.append({"split": split, "budget": b, "n": len(g), "median_revenue": float(g.y_true.median()),
                         "share_below_1M": float((g.y_true < 1e6).mean()),
                         "share_at_least_100M": float((g.y_true >= 1e8).mean()),
                         "sd_log_revenue": float(np.sqrt(var)), "RMSLE": float(np.sqrt(mse)),
                         "R2_within_group": 1 - mse / var})
    bud = pd.DataFrame(rows)
    bud.to_csv(config.OUTPUTS / "budget_group_analysis.csv", index=False)
    show("E5b. Budget known vs missing", bud.set_index(["split", "budget"]),
         {"median_revenue": "{:,.0f}", "share_below_1M": "{:.1%}", "share_at_least_100M": "{:.1%}",
          "sd_log_revenue": "{:.3f}", "RMSLE": "{:.3f}", "R2_within_group": "{:.3f}"})

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(np.log10(d.y_true), np.log10(d.y_pred), s=6, alpha=0.5, color="#4C78A8")
    lim = [4.5, 9.5]
    ax[0].plot(lim, lim, color="black", lw=1)
    ax[0].plot(lim, [v + np.log10(2) for v in lim], ls="--", color="gray", lw=1)
    ax[0].plot(lim, [v - np.log10(2) for v in lim], ls="--", color="gray", lw=1)
    ax[0].set_xlabel("log10 actual revenue (USD)")
    ax[0].set_ylabel("log10 predicted revenue (USD)")
    ax[0].set_title(f"{best_name}, test (dashed: within 2x)")
    cqr_name = "lgbm_quantile_tabular_text_cqr" if best_name.endswith("text") else "lgbm_quantile_tabular_cqr"
    q = (pd.read_csv(config.PRED / f"{cqr_name}.csv").query("split == 'test'")
         .sort_values("y_pred").reset_index(drop=True))
    x = np.arange(len(q))
    ax[1].fill_between(x, np.log10(q.lo.clip(1)), np.log10(q.hi), color="#4C78A8", alpha=0.25, label="80% interval (CQR)")
    ax[1].scatter(x, np.log10(q.y_true), s=3, color="black", label="actual")
    ax[1].plot(x, np.log10(q.y_pred), color="#F58518", lw=1, label="median prediction")
    ax[1].set_xlabel("test films sorted by prediction")
    ax[1].set_ylabel("log10 revenue (USD)")
    ax[1].set_title(cqr_name)
    ax[1].legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(config.FIG / "test_predictions.png", dpi=150)
    plt.close()

    # ---------------- E6. Was the budget on TMDB before release?
    # data/raw/budget_history.jsonl (tmdb_crawler.py --budget-history): all edits of the budget field from 365 days
    # before to 365 days after release. Categories:
    # - entered before release: the last pre-release edit has value >= MIN_BUDGET (that value was available before release);
    #   an edit with value 0 is the default at entry creation or a cleared field, not a valid budget;
    # - entered after release: no valid budget before release, a valid edit within 365 days after release;
    # - undetermined: no valid edit in either window.
    # Strict test: keep only budgets entered before release in the test set, set the rest to missing, and predict
    # again with the same model (lgbm_tabular hyperparameters, fitted on train+val). The training set is unchanged.
    te = sets["test"]
    bh_path = config.RAW / "budget_history.jsonl"
    if not bh_path.exists() or "log_budget" not in TAB:
        print("\nE6: budget_history.jsonl not found or budget not selected; skipped")
    else:
        bh = pd.read_json(bh_path, lines=True).drop_duplicates("id")
        raw_te = raw["test"].set_index("tmdb_id")
        with_budget = raw_te[raw_te.budget_nominal.notna()]
        missing = sorted(set(with_budget.index) - set(bh.id))
        assert not missing, f"{len(missing)} test films with a budget have no edit history: run --budget-history"

        def last_valid(changes):
            v = changes[-1][1] if len(changes) else None
            return float(v) if isinstance(v, (int, float)) and v >= config.MIN_BUDGET else np.nan

        def has_valid(changes):
            return any(isinstance(v, (int, float)) and v >= config.MIN_BUDGET for _, v in changes)
        bh = bh[bh.id.isin(with_budget.index)].copy()
        bh["pre_value"] = bh.pre_release_changes.map(last_valid)
        bh["category"] = np.where(bh.pre_value.notna(), "entered before release",
                                  np.where(bh.post_release_changes.map(has_valid), "entered after release",
                                           "undetermined"))
        bh["budget_nominal_now"] = bh.id.map(with_budget.budget_nominal)
        bh["same_as_now"] = np.isclose(bh.pre_value, bh.budget_nominal_now, rtol=0.05)
        print(f"\nE6. Test films with a budget: {len(with_budget)}; with an edit history: {len(bh)}")
        summary = bh.groupby("category").agg(n=("id", "size"))
        summary["share"] = summary.n / summary.n.sum()
        show("E6. Budget entry time", summary, {"share": "{:.1%}"})
        pre = bh[bh.category == "entered before release"]
        print(f"Of the {len(pre)} budgets entered before release, {pre.same_as_now.mean():.1%} of the last "
              "pre-release values are within 5% of the current value")
        bh.drop(columns=["pre_release_changes", "post_release_changes"]).to_csv(
            config.OUTPUTS / "budget_history_test.csv", index=False)
        summary.assign(same_as_now_share=np.nan).to_csv(config.OUTPUTS / "budget_history_summary.csv")

        m = LGBMRegressor(**LGB_BASE, **P_TAB).fit(*xy(pretest(sets), TAB))
        strict = te.copy()
        known = strict.tmdb_id.map(bh.set_index("id")["pre_value"])   # nominal budget available before release
        fac = strict.cpi_factor if config.INFLATION else 1.0
        strict["log_budget"] = np.log1p(known * fac)
        strict["budget_missing"] = known.isna().astype(int)
        yte = to_nominal(te, te.revenue)
        res = {}
        for label, dd in [("normal (current TMDB budget)", te), ("strict (only budgets entered before release)", strict)]:
            p = to_nominal(dd, np.expm1(m.predict(xy(dd, TAB)[0])))
            res[label] = {"test_RMSLE": rmsle(yte, p), "test_within_2x": within_factor(yte, p),
                          "films_with_budget": int((dd.budget_missing == 0).sum())}
        strict_tab = pd.DataFrame(res).T
        strict_tab.to_csv(config.OUTPUTS / "budget_strict_test.csv")
        show("E6. Strict pre-release budget test", strict_tab, {"test_RMSLE": "{:.3f}", "test_within_2x": "{:.1%}"})

    # ---------------- E7. Cast, crew and homepage edits before vs after release (random test sample)
    ch_path = config.RAW / "credit_history.jsonl"
    if not ch_path.exists():
        print("\nE7: credit_history.jsonl not found; skipped")
    else:
        ch = pd.read_json(ch_path, lines=True)
        rows = []
        for key in ["cast", "crew", "homepage"]:
            pre_add = ch.pre.map(lambda d: d.get(f"{key}_added", 0))
            post_add = ch.post.map(lambda d: d.get(f"{key}_added", 0))
            any_post = ch.post.map(lambda d: sum(v for k, v in d.items() if k.startswith(key + "_")))
            tot = pre_add.sum() + post_add.sum()
            rows.append({"field": key, "films": len(ch),
                         "films_with_additions_after_release": int((post_add > 0).sum()),
                         "share_films_with_additions_after_release": float((post_add > 0).mean()),
                         "films_with_any_edit_after_release": int((any_post > 0).sum()),
                         "additions_before_release": int(pre_add.sum()), "additions_after_release": int(post_add.sum()),
                         "share_of_additions_after_release": float(post_add.sum() / tot) if tot else np.nan})
        e7 = pd.DataFrame(rows).set_index("field")
        e7.to_csv(config.OUTPUTS / "credit_history_summary.csv")
        show("E7. Additions to cast / crew / homepage within 365 days before vs after release", e7,
             {"share_films_with_additions_after_release": "{:.1%}", "share_of_additions_after_release": "{:.1%}"})

    # ---------------- update the unified comparison table (adds the CQR models)
    print()
    evaluate.main()


if __name__ == "__main__":
    main()
