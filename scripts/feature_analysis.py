"""Feature analysis and feature-group selection (main configuration only; pre-test films only).

Input:  <features>/{train,val}_features.csv (the test split is not read)
Output: <analysis>/feature_stats.csv            per feature: coverage, Pearson, Spearman, mutual information (train),
                                                permutation importance (val)
        <analysis>/permutation_importance.csv   per group: val RMSLE increase when the group's columns are permuted
        <analysis>/redundancy.csv               feature pairs with |Pearson| >= 0.8 (train)
        <analysis>/group_ablation.csv           CV RMSLE without each group, with paired bootstrap intervals
        <analysis>/backward_elimination.csv     greedy removal of groups that do not help
        <analysis>/season_reduction.csv         all date encodings vs. month only
        <analysis>/constant_sensitivity.csv     TOP_CAST, TOP_COMPANIES, TOP_LANGUAGES, HISTORY_LAG_DAYS, HIST_STATS
        <analysis>/feature_group_summary.csv    summary table per group (also written as feature_analysis.md)
        <analysis>/feature_analysis.md          summary table per group
        <features>/selected_features.json       columns used by the models

Method:
- Correlations and mutual information are computed on the training split, each on the rows where the feature is
  not missing (pairwise-complete); the coverage column says how many rows that is. Mutual information
  (sklearn mutual_info_regression, k-NN estimator) also captures non-monotonic relations.
- Permutation importance: LightGBM (src/models.LGB_ANALYSIS) fitted on train, scored on val; each feature (and each
  group, all its columns permuted together with the same row order) is permuted 5 times.
- Group ablation and selection use rolling-origin CV (src/models.py) with LGB_ANALYSIS. Decision rule, fixed before
  looking at the results: backward elimination - repeatedly remove the group whose removal lowers the pooled CV RMSLE
  the most, as long as removing it does not increase the CV RMSLE (a group is kept only if it helps on validation).
- Constants: each alternative value is compared with the configured value on the selected groups. Decision rule:
  keep the configured value unless an alternative lowers the CV RMSLE with a 95% paired bootstrap interval that
  excludes 0. HISTORY_LAG_DAYS is a leakage-safety rule and is not chosen by performance; its sensitivity is reported.

Usage: python scripts/feature_analysis.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.features import (FEATURE_GROUPS, SELECTION_FILE, TARGET, build_features, candidate_columns,  # noqa: E402
                          default_params, groups_of)
from src.metrics import paired_bootstrap  # noqa: E402
from src.models import LGB_ANALYSIS, fold_description, folds_for, make_lgb_analysis, pretest, xy  # noqa: E402
from src.schema import load_split  # noqa: E402

warnings.filterwarnings("ignore")


def _fit_pred(X, y, tr, va):
    return make_lgb_analysis().fit(X[tr], y[tr]).predict(X[va])


def oof_many(designs, y, folds):
    """designs: {name: pre-test design matrix}. Returns {name: squared log errors over all CV windows}."""
    names = list(designs)
    tasks = [(n, k) for n in names for k in range(len(folds))]
    res = Parallel(n_jobs=config.N_JOBS)(delayed(_fit_pred)(designs[n], y, folds[k][0], folds[k][1])
                                         for n, k in tasks)
    idx = np.concatenate([va for _, va in folds])
    out = {}
    for n in names:
        p = np.concatenate([res[tasks.index((n, k))] for k in range(len(folds))])
        out[n] = (p - y[idx]) ** 2
    return out


def rmse(sq):
    return float(np.sqrt(np.mean(sq)))


def compare(sq, ref):
    """Rows of (name, cv_RMSLE, delta vs ref, 95% interval) for every entry of sq."""
    rows = []
    for n, s in sq.items():
        d, lo, hi = paired_bootstrap(sq[ref], s) if n != ref else (0.0, 0.0, 0.0)
        rows.append({"variant": n, "cv_RMSLE": rmse(s), "delta_vs_ref": d, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def main():
    config.ANALYSIS.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(config.FEATURES / "train_features.csv", parse_dates=["release_date"])
    va = pd.read_csv(config.FEATURES / "val_features.csv", parse_dates=["release_date"])
    sets = {"train": tr, "val": va}
    cand = candidate_columns(tr)
    groups = groups_of(cand)
    pt = pretest(sets)
    y = pt[TARGET].values
    folds = folds_for(sets)
    print(f"{len(cand)} candidate features in {len(groups)} groups")
    print("Rolling-origin CV folds:\n" + fold_description(sets).to_string(index=False))

    # 1. Per-feature statistics on the training split (pairwise-complete rows).
    rows = []
    for c in cand:
        m = tr[c].notna()
        x, t = tr.loc[m, c].astype(float), tr.loc[m, TARGET]
        const = x.nunique() < 2
        mi = mutual_info_regression(x.values.reshape(-1, 1), t.values, discrete_features=bool(x.nunique() <= 2),
                                    random_state=config.SEED)[0] if not const else 0.0
        rows.append({"feature": c, "group": [g for g, cs in groups.items() if c in cs][0],
                     "coverage": float(m.mean()), "n_rows": int(m.sum()),
                     "pearson": np.nan if const else float(np.corrcoef(x, t)[0, 1]),
                     "spearman": np.nan if const else float(spearmanr(x, t).statistic),
                     "mutual_info": float(mi)})
    stats = pd.DataFrame(rows)

    # 2. Permutation importance on val (model fitted on train only).
    Xtr, ytr = xy(tr, cand)
    Xva, yva = xy(va, cand)
    model = make_lgb_analysis().fit(Xtr, ytr)
    base = rmse((model.predict(Xva) - yva) ** 2)
    rng = np.random.default_rng(config.SEED)
    perms = [rng.permutation(len(Xva)) for _ in range(5)]

    def perm_score(col_idx):
        out = []
        for p in perms:
            Xp = Xva.copy()
            Xp[:, col_idx] = Xva[p][:, col_idx]
            out.append(rmse((model.predict(Xp) - yva) ** 2) - base)
        return float(np.mean(out)), float(np.std(out))
    imp = [{"feature": c, **dict(zip(["perm_importance", "perm_std"], perm_score([j])))} for j, c in enumerate(cand)]
    stats = stats.merge(pd.DataFrame(imp), on="feature")
    stats.to_csv(config.ANALYSIS / "feature_stats.csv", index=False)
    gimp = {g: perm_score([cand.index(c) for c in cs])[0] for g, cs in groups.items()}
    pd.DataFrame({"group": list(gimp), "group_perm_importance": list(gimp.values())}).to_csv(
        config.ANALYSIS / "permutation_importance.csv", index=False)
    print(f"\nVal RMSLE of the analysis model (train only, all candidates): {base:.4f}")
    weak = stats[stats.pearson.abs() < 0.05]
    print(f"{len(weak)} features with |Pearson| < 0.05; of these, {int((weak.perm_importance <= 0).sum())} have "
          f"permutation importance <= 0 and {int((weak.mutual_info < 0.01).sum())} have mutual information < 0.01")

    # 3. Redundancy: highly correlated feature pairs (training split).
    C = tr[cand].astype(float).corr()
    red = [{"feature_a": a, "feature_b": b, "pearson": float(C.loc[a, b])}
           for i, a in enumerate(cand) for b in cand[i + 1:] if abs(C.loc[a, b]) >= 0.8]
    red = pd.DataFrame(red, columns=["feature_a", "feature_b", "pearson"]).sort_values("pearson", key=abs,
                                                                                      ascending=False)
    red.to_csv(config.ANALYSIS / "redundancy.csv", index=False)
    print(f"\n{len(red)} feature pairs with |Pearson| >= 0.8:\n" + red.round(3).to_string(index=False))

    # 4. Group ablation (all candidates as reference).
    def design(cols):
        return pt[cols].astype(float).values
    designs = {"all candidates": design(cand)}
    for g, cs in groups.items():
        designs[f"- {g}"] = design([c for c in cand if c not in cs])
    sq = oof_many(designs, y, folds)
    abl = compare(sq, "all candidates")
    abl["group"] = abl.variant.str.removeprefix("- ").replace("all candidates", "")
    abl.to_csv(config.ANALYSIS / "group_ablation.csv", index=False)
    print("\nGroup ablation (CV RMSLE without each group; delta > 0 means the group helps):\n"
          + abl.round(4).to_string(index=False))

    # 5. Backward elimination of groups.
    current = list(groups)
    cur_sq = sq["all candidates"]
    steps = [{"step": 0, "removed": "", "n_groups": len(current), "cv_RMSLE": rmse(cur_sq)}]
    while len(current) > 1:
        cols_of = lambda gs: [c for c in cand if any(c in groups[g] for g in gs)]  # noqa: E731
        trial = oof_many({g: design(cols_of([h for h in current if h != g])) for g in current}, y, folds)
        best_g = min(trial, key=lambda g: rmse(trial[g]))
        if rmse(trial[best_g]) > rmse(cur_sq):
            break
        current.remove(best_g)
        cur_sq = trial[best_g]
        steps.append({"step": len(steps), "removed": best_g, "n_groups": len(current), "cv_RMSLE": rmse(cur_sq)})
        print(f"  removed {best_g}: CV RMSLE {rmse(cur_sq):.4f}")
    elim = pd.DataFrame(steps)
    elim.to_csv(config.ANALYSIS / "backward_elimination.csv", index=False)
    selected_groups = [g for g in groups if g in current]
    dropped = [g for g in groups if g not in current]
    sel_cols = [c for c in cand if any(c in groups[g] for g in selected_groups)]
    d, lo, hi = paired_bootstrap(sq["all candidates"], cur_sq)
    print(f"\nSelected {len(selected_groups)} groups ({len(sel_cols)} features); dropped: {dropped}")
    print(f"Selected vs all candidates: CV RMSLE {rmse(cur_sq):.4f} vs {rmse(sq['all candidates']):.4f}, "
          f"delta {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # 6. Redundant date encodings: month only instead of the whole season group (if the group was kept).
    if "season" in selected_groups:
        month_only = [c for c in sel_cols if c not in groups["season"] or c == "month"]
        sq_m = oof_many({"month only": design(month_only)}, y, folds)
        sea = compare({"all season encodings": cur_sq, **sq_m}, "all season encodings")
        sea.to_csv(config.ANALYSIS / "season_reduction.csv", index=False)
        print("\nSeason encodings:\n" + sea.round(4).to_string(index=False))
        if sea.iloc[1].delta_vs_ref <= 0:          # month alone is not worse: drop the redundant encodings
            sel_cols, cur_sq = month_only, sq_m["month only"]
            print("Month alone is not worse; the other date encodings are dropped")

    # 7. Sensitivity of the feature constants (on the selected columns; rebuilt features, same CV folds).
    raw = {s: load_split(config.SPLITS / f"{s}_raw.csv") for s in ["train", "val", "test"]}
    defaults = default_params()
    variants = []
    if "hist_cast" in selected_groups:
        variants += [("top_cast", v) for v in [1, 3, 5, 10]]
    if "company_onehot" in selected_groups:
        variants += [("top_companies", v) for v in [10, 30, 60, 100]]
    if "language" in selected_groups:
        variants += [("top_languages", v) for v in [5, 10, 20]]
    if any(g.startswith("hist_") for g in selected_groups):
        variants += [("lag_days", v) for v in [90, 180, 365]]
        variants += [("hist_stats", v) for v in [("mean",), ("max",), ("mean", "max")]]
    sens_designs, info = {}, []
    for k, v in variants:
        name = f"{k}={v if not isinstance(v, tuple) else '+'.join(v)}"
        if v == defaults[k]:
            sens_designs[name] = design(sel_cols)
        else:
            fs, _ = build_features(raw["train"], raw["val"], raw["test"], params={k: v})
            fpt = pretest(fs)
            assert (fpt.tmdb_id.values == pt.tmdb_id.values).all()
            fc = candidate_columns(fs["train"])
            g_new = groups_of(fc)
            cols = [c for c in fc if any(c in g_new.get(g, []) for g in selected_groups)
                    and (c in sel_cols or not any(c in groups.get(g, []) for g in ["season"]))]
            sens_designs[name] = fpt[cols].astype(float).values
        info.append((name, k, v == defaults[k]))
    sens_rows = []
    if sens_designs:
        sq_s = oof_many(sens_designs, y, folds)
        for name, k, is_default in info:
            ref = [n for n, kk, dflt in info if kk == k and dflt][0]
            dd, l2, h2 = paired_bootstrap(sq_s[ref], sq_s[name]) if name != ref else (0.0, 0.0, 0.0)
            sens_rows.append({"constant": k, "variant": name, "configured": is_default, "cv_RMSLE": rmse(sq_s[name]),
                              "delta_vs_configured": dd, "ci_low": l2, "ci_high": h2,
                              "better_with_ci_excluding_0": bool(h2 < 0)})
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(config.ANALYSIS / "constant_sensitivity.csv", index=False)
    if len(sens):
        print("\nConstant sensitivity (delta vs configured value; negative = better):\n"
              + sens.round(4).to_string(index=False))
        flagged = sens[sens.better_with_ci_excluding_0 & (sens.constant != "lag_days")]
        if len(flagged):
            print("NOTE: these alternatives are better than the configured value (update src/config.py):\n"
                  + flagged.to_string(index=False))

    # 8. Summary per group and the selection file.
    st = stats.groupby("group").agg(n_features=("feature", "size"), min_coverage=("coverage", "min"),
                                    max_abs_pearson=("pearson", lambda s: s.abs().max()),
                                    max_abs_spearman=("spearman", lambda s: s.abs().max()),
                                    max_mutual_info=("mutual_info", "max"))
    st["group_perm_importance"] = pd.Series(gimp)
    a = abl.set_index("group").drop(index="")
    st["ablation_delta"] = a.delta_vs_ref
    st["ablation_ci"] = [f"[{lo_:+.4f}, {hi_:+.4f}]" for lo_, hi_ in zip(a.ci_low.reindex(st.index),
                                                                         a.ci_high.reindex(st.index))]
    st["decision"] = ["keep" if g in selected_groups else "drop" for g in st.index]
    st["reason"] = [FEATURE_GROUPS[g][1] for g in st.index]
    st = st.reindex([g for g in FEATURE_GROUPS if g in st.index])
    st.to_csv(config.ANALYSIS / "feature_group_summary.csv")
    md = ["# Feature analysis", "", "Generated by `scripts/feature_analysis.py` (pre-test films only).", "",
          f"Analysis model: LightGBM {json.dumps(LGB_ANALYSIS)}; "
          f"rolling-origin CV with {len(folds)} folds; val RMSLE of the analysis model with all candidates: "
          f"{base:.4f}.", "",
          "Columns: coverage = share of training films with a non-missing value (correlations use those rows); "
          "Pearson/Spearman/MI = largest absolute value within the group (training split); permutation = val "
          "RMSLE increase when the group's columns are permuted together; ablation = CV RMSLE change when the group "
          "is removed from all candidates (positive = the group helps), with a 95% paired bootstrap interval; "
          "decision = result of backward elimination.", "",
          st.drop(columns="reason").round(4).reset_index().to_markdown(index=False), "",
          f"Backward elimination:\n\n{elim.round(4).to_markdown(index=False)}", "",
          f"Selected vs all candidates: CV RMSLE {rmse(cur_sq):.4f} vs {rmse(sq['all candidates']):.4f}."]
    (config.ANALYSIS / "feature_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + st.drop(columns="reason").round(4).to_string())
    sel = {"columns": sel_cols, "selected_groups": selected_groups, "dropped_groups": dropped,
           "cv_RMSLE_selected": rmse(cur_sq), "cv_RMSLE_all_candidates": rmse(sq["all candidates"])}
    (config.FEATURES / SELECTION_FILE).write_text(json.dumps(sel, indent=2))
    print(f"\n{len(sel_cols)} selected features written to {(config.FEATURES / SELECTION_FILE).relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
