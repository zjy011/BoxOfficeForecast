"""Stage 2: build the candidate pre-release features and run the leakage checks.

Input:  <splits>/{train,val,test}_raw.csv (from data_retrieval/build_dataset.py)
Output: <features>/{train,val,test}_features.csv, FEATURES.md, feature_manifest.json and leakage_checks.csv

Design (reasons for each feature group are in src/features.FEATURE_GROUPS; which groups are kept is decided by
scripts/feature_analysis.py on pre-test films only):
- popularity, vote_count, vote_average (values at collection time, reflecting post-release activity) and keywords
  (TMDB users can add them after release) are never used.
- Past-film revenue features for directors, lead cast, writers, production companies and collections use only films
  released at least HISTORY_LAG_DAYS before the target film (checked by a perturbation test below).
- One-hot vocabularies come from the training split only.

Usage: python scripts/feature_engineering.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.features import (FEATURE_DOC, FEATURE_GROUPS, ID_COLS, POST_RELEASE_COLS, TARGET, build_features,  # noqa: E402
                          candidate_columns, groups_of, leakage_check)
from src.schema import load_split  # noqa: E402


def main():
    raw = {s: load_split(config.SPLITS / f"{s}_raw.csv") for s in ["train", "val", "test"]}
    print("raw splits:", {s: d.shape for s, d in raw.items()})

    # 1. Build features. history_mode="rolling": when predicting a film, the revenue of every earlier film that
    #    satisfies the time lag (in any split) is treated as known, as defined in proposal 3c.
    sets, vocab = build_features(raw["train"], raw["val"], raw["test"], history_mode="rolling")
    cols = candidate_columns(sets["train"])
    groups = groups_of(cols)
    print(f"{len(cols)} candidate features in {len(groups)} groups: "
          + ", ".join(f"{g} ({len(c)})" for g, c in groups.items()))

    # 2. Leakage checks: (a) no post-release field is a feature; (b) perturbation test, see src/features.leakage_check.
    assert not set(POST_RELEASE_COLS) & set(cols), "a post-release field is used as a feature"
    assert "log_revenue" not in cols
    for s, d in sets.items():
        assert d.columns.tolist() == sets["train"].columns.tolist(), f"{s}: inconsistent output schema"
        assert candidate_columns(d) == cols, f"{s}: inconsistent feature columns"
        forbidden = set(POST_RELEASE_COLS) - {"revenue"}  # revenue remains a label, never an input
        assert not forbidden & set(d.columns), f"{s}: post-release fields in output"
        assert not np.isinf(d[cols].to_numpy(dtype=float)).any(), f"{s}: infinite features"
        assert np.isfinite(d[["revenue", TARGET]].to_numpy(dtype=float)).all(), f"{s}: invalid labels"
    allm = pd.concat([raw["train"], raw["val"], raw["test"]], ignore_index=True)
    chk = leakage_check(allm, n_cutoffs=5)
    print("\nLeakage perturbation test:\n" + chk.to_string(index=False))
    assert chk["features_unchanged"].all(), "history features use the film's own or future revenue"
    assert chk["later_features_changed"].all(), "the perturbation changed no later film; the test is not informative"
    print("Leakage checks passed")

    # 3. Coverage of history features (NaN = the entity has no qualifying past film in the dataset).
    hist_cols = [c for c in cols if c.startswith("hist_") and not c.endswith("_count")]
    cov = pd.DataFrame({s: d[hist_cols].notna().mean() for s, d in sets.items()})
    print("\nShare of films with a non-missing history feature:\n" + cov.map("{:.1%}".format).to_string())

    # 4. Save.
    config.FEATURES.mkdir(parents=True, exist_ok=True)
    for s, d in sets.items():
        d.to_csv(config.FEATURES / f"{s}_features.csv", index=False)
    chk.to_csv(config.FEATURES / "leakage_checks.csv", index=False)
    manifest = {
        "feature_columns": cols,
        "id_columns": ID_COLS,
        "label_columns": ["revenue", TARGET],
        "excluded_columns": POST_RELEASE_COLS,
        "n_features": len(cols),
        "history_mode": "rolling",
        "history_lag_days": config.HISTORY_LAG_DAYS,
        "top_cast": config.TOP_CAST,
        "history_rule": "source_date < target_date AND source_date <= target_date - lag_days",
        "count_rule": "source_date < target_date; counts do not use revenue",
        "history_scope": "Only films retained in this dataset; not complete filmographies",
        "vocabulary_fitted_on": "train",
        "vocabulary": {"genres": vocab["genres"], "languages": vocab["languages"],
                       "companies": [{"id": int(cid), "name": name} for cid, name in vocab["companies"]]},
        "feature_groups": groups,
        "splits": {s: {"n_rows": len(d), "n_columns": len(d.columns)} for s, d in sets.items()},
        "history_leakage_checks_passed": bool(chk["features_unchanged"].all() and chk["later_features_changed"].all()),
        "limitations": ["Rolling history may use earlier validation/test revenues once the lag has elapsed",
                        "Collection-time metadata are not fully verified as available before release"],
    }
    (config.FEATURES / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Feature description", "", "Generated by `scripts/feature_engineering.py`.", "",
             f"History lag: {config.HISTORY_LAG_DAYS} days; lead actors: top {config.TOP_CAST} by billing order; "
             f"history statistics: {', '.join(config.HIST_STATS)} and count; history mode: rolling; "
             f"COMPANY_ONEHOT = {config.COMPANY_ONEHOT}; INFLATION = {config.INFLATION}; "
             f"MIN_REVENUE = {config.MIN_REVENUE}.", "",
             "## Model input contract", "",
             "Use `feature_manifest.json` -> `feature_columns` for candidate model inputs. "
             "The CSV files also contain identifiers and the labels `revenue` / `log_revenue`; "
             "do not pass these columns to a model as features. `selected_features.json` is produced "
             "separately by feature analysis and may select a subset of these candidates.", "",
             "Explicitly excluded signals: `popularity`, `vote_count`, `vote_average`, `keywords`, "
             "and raw `revenue_nominal`. `revenue` is retained only as a label.", "",
             "## History rules and limitations", "",
             "- Revenue statistics require both source_date < target_date and "
             "source_date <= target_date - history_lag_days. Same-day films never contribute revenue, even at lag 0.",
             "- Mean/max features use log1p(revenue); a missing history remains NaN. "
             "Missing/non-finite/negative source revenues are ignored.",
             "- Count features count strictly earlier film appearances without using their revenues. "
             "For cast, counts are summed across the lead actors, so a shared past film may count for multiple actors.",
             "- Rolling history assumes predictions are made at each film's release date; "
             "earlier val/test film revenues may become available after the lag. "
             "This is not a single forecast made for the whole test period at its start.",
             "- Histories cover only films retained by dataset cleaning, not complete filmographies.",
             "- Budget, homepage, credits and other metadata are collection-time snapshots. "
             "Removing popularity/votes does not prove all remaining metadata were available before release.",
             "- `leakage_checks.csv` records the five history-revenue perturbation checks. "
             "These checks do not verify metadata edit times or model-training label availability.", "",
             "## Feature definitions", "", "| Feature | Meaning |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in FEATURE_DOC.items()]
    lines += ["", "## Candidate feature groups", "", "| Group | Features | Reason |", "|---|---|---|"]
    lines += [f"| `{g}` | {len(groups[g])} | {FEATURE_GROUPS[g][1]} |" for g in FEATURE_GROUPS if g in groups]
    lines += ["", "Which groups the models use is decided by `scripts/feature_analysis.py` "
              "(`selected_features.json`, README section \"Feature analysis\").", "",
              f"Genre vocabulary (training set): {vocab['genres']}", "",
              f"Language vocabulary (top {config.TOP_LANGUAGES} in the training set): {vocab['languages']}", ""]
    if config.COMPANY_ONEHOT:
        lines += [f"Company vocabulary (top {config.TOP_COMPANIES} in the training set): "
                  f"{[name for _, name in vocab['companies']]}", ""]
    lines += [f"Candidate features ({len(cols)}):", "", ", ".join(f"`{c}`" for c in cols)]
    (config.FEATURES / "FEATURES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nsaved to", config.FEATURES.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
