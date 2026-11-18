"""Stage 4: text features, tabular+text models, KNN and unified evaluation.

Outputs:
- <features>/{train,val,test}_text.csv: PCA-reduced text features (PCA fitted on the training split only)
- predictions of the text-only, tabular+text and KNN models in <predictions>/; CV tables in <analysis>/
- <outputs>/model_comparison.{csv,md} via evaluate.py

Design:
- Text-only Ridge on the 768-d embeddings: how much information the text carries on its own.
- LightGBM on tabular features + a PCA of the embeddings: 768 dense dimensions next to the tabular features (68 selected in the main configuration) would
  dominate the column sampling of the trees, so the embeddings are compressed with a PCA fitted on the training split.
  The number of components k is selected by rolling-origin CV together with the tree structure; k = 0 (no text) is
  one of the candidates, so the CV decides whether text is used at all (the feedback asked for this ablation).
- KNN regression: predicts a film from the most similar earlier films, the "comparable films" approach of proposal 4c.
  Distance = standardized tabular features plus the standardized text PCA columns multiplied by a weight w_text;
  w_text = 0 means tabular features only. k (neighbors), the weighting and w_text are selected by CV.

Usage: python scripts/text_and_knn.py
"""
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate  # noqa: E402
from src import config  # noqa: E402
from src.features import feature_columns  # noqa: E402
from src.models import (LGB_BASE, boundary_report, cv_search, folds_for, load_feature_sets, pretest,  # noqa: E402
                        run_point, run_quantile, save_search, xy)
from src.schema import load_split  # noqa: E402
from src.text import get_text_features  # noqa: E402
from tabular_models import LGB_NATURAL, N_TREES, _tree_check, make_lgb  # noqa: E402

warnings.filterwarnings("ignore")
PCA_K = [0, 2, 4, 8, 16, 32]
TEXT_LGB_GRID = {"num_leaves": [7, 15, 31, 63], "min_child_samples": [20, 50, 100, 200]}
KNN_GRID = {"n_neighbors": [5, 10, 20, 40, 80], "weights": ["uniform", "distance"], "w_text": [0.0, 0.25, 0.5, 1.0, 2.0]}
KNN_NATURAL = {"n_neighbors": (1, None), "w_text": (0.0, None)}
RIDGE_TEXT_GRID = {"alpha": [10, 100, 1000, 10000, 100000]}


def _scale(X, w):
    return X * w


def make_knn(n_neighbors, weights, w_text, n_tab, k):
    """The first n_tab columns are tabular features, the next k are text PCA columns.
    Tabular: median imputation + missing indicators + standardization. Text: standardization, then multiplied by w_text."""
    parts = [("tab", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
              list(range(n_tab)))]
    if k:
        parts.append(("txt", make_pipeline(StandardScaler(), FunctionTransformer(_scale, kw_args={"w": w_text})),
                      list(range(n_tab, n_tab + k))))
    return make_pipeline(ColumnTransformer(parts), KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights))


def main():
    sets = load_feature_sets()
    raw = {s: load_split(config.SPLITS / f"{s}_raw.csv") for s in sets}
    for s in sets:   # feature tables and raw tables share the same row order (sorted by release date); verify
        assert (sets[s]["tmdb_id"].values == raw[s]["tmdb_id"].values).all()
    tab_cols = feature_columns(sets["train"])
    folds = folds_for(sets)
    P_TAB = json.loads((config.PRED / "lgbm_tabular.json").read_text())["params"]

    # 1. Text representation (config.TEXT_MODE: mpnet / tfidf).
    emb, text_method, coverage = get_text_features(raw)
    print("Text representation:", text_method, "; embedding coverage:", {s: round(c, 3) for s, c in coverage.items()})

    # 2. Text-only model (Ridge).
    E = {s: pd.DataFrame(emb[s], columns=[f"emb_{j}" for j in range(emb[s].shape[1])]) for s in sets}
    id_cols = ["imdb_id", "tmdb_id", "title", "release_date", "cpi_factor", "revenue", "log_revenue"]
    text_only = {s: pd.concat([sets[s][id_cols], E[s]], axis=1) for s in sets}
    emb_cols = list(E["train"].columns)
    make_r = lambda alpha: make_pipeline(StandardScaler(), Ridge(alpha=alpha))  # noqa: E731
    best_r, tab, g = cv_search(make_r, RIDGE_TEXT_GRID, *xy(pretest(text_only), emb_cols), folds, expand={"alpha": 3})
    save_search("ridge_text_only", tab, best_r, boundary_report(best_r, g))
    run_point("ridge_text_only", make_r, best_r, text_only, emb_cols, group="text",
              extra_meta={"text_method": text_method})

    # 3. LightGBM on tabular + text PCA. Learning rate and subsampling are taken from lgbm_tabular; k, the tree
    #    structure and the number of trees are selected by CV. k = 0 is the tabular-only model under the same grid.
    fixed = {k: P_TAB[k] for k in ["learning_rate", "subsample", "colsample_bytree"]}

    def with_text(k):
        if k == 0:
            return sets, [], None
        pca = PCA(n_components=k, random_state=config.SEED).fit(emb["train"])
        cols = [f"txt_{j}" for j in range(k)]
        out = {s: pd.concat([sets[s], pd.DataFrame(pca.transform(emb[s]), columns=cols)], axis=1) for s in sets}
        return out, cols, pca

    grid = {**TEXT_LGB_GRID, **{k: [v] for k, v in fixed.items()}}
    rows, ks = [], list(PCA_K)
    i = 0
    while i < len(ks):
        k = ks[i]
        S, txt_cols, _ = with_text(k)
        p, tab, g = cv_search(make_lgb, grid, *xy(pretest(S), tab_cols + txt_cols), folds, n_estimators=N_TREES,
                              expand={"num_leaves": 2, "min_child_samples": 2}, natural=LGB_NATURAL)
        tab.insert(0, "k", k)
        rows.append(tab)
        print(f"k = {k}: best cv_RMSLE {tab.cv_RMSLE.iloc[0]:.4f} with {p}")
        for line in boundary_report(p, g, LGB_NATURAL) + _tree_check(p, tab):
            print(f"  boundary check: {line}")
        i += 1
        if i == len(ks):          # widen the k range if the best k is the largest searched
            best_k = pd.concat(rows).sort_values("cv_RMSLE").k.iloc[0]
            if best_k == max(ks) and max(ks) < 256:
                ks.append(max(ks) * 2)
    search = pd.concat(rows).sort_values("cv_RMSLE").reset_index(drop=True)
    per_k = search.groupby("k").cv_RMSLE.min()
    print("\nBest cv_RMSLE per number of text components k (k = 0: no text):\n" + per_k.round(4).to_string())
    top = search.iloc[0]
    K = int(top["k"])
    best_lgb = {"num_leaves": int(top.num_leaves), "min_child_samples": int(top.min_child_samples),
                "n_estimators": int(top.n_estimators), **fixed}
    save_search("lgbm_tabular_text", search, {"k": K, **best_lgb},
                [f"k={K} among searched {sorted(ks)}" + (" (k = 0: text not selected)" if K == 0 else "")])

    # The tabular+text model is always reported (text ablation requested in the feedback). If the CV selects k = 0,
    # the best k > 0 is used for this ablation model and the README states that text was not selected.
    K_txt = K if K > 0 else int(per_k.drop(0).idxmin())
    tk = search[search.k == K_txt].iloc[0]
    p_txt = {"num_leaves": int(tk.num_leaves), "min_child_samples": int(tk.min_child_samples),
             "n_estimators": int(tk.n_estimators), **fixed}
    S, txt_cols, pca = with_text(K_txt)
    print(f"Tabular+text model: k = {K_txt}; PCA explained variance ratio = {pca.explained_variance_ratio_.sum():.3f}; "
          f"LightGBM parameters {p_txt}")
    for s in sets:
        S[s][["tmdb_id"] + txt_cols].to_csv(config.FEATURES / f"{s}_text.csv", index=False)
    meta = {"pca_k": K_txt, "text_method": text_method, "text_selected_by_cv": K > 0,
            "cv_RMSLE_by_k": {int(k): float(v) for k, v in per_k.items()}}
    run_point("lgbm_tabular_text", make_lgb, p_txt, S, tab_cols + txt_cols, group="tabular+text", extra_meta=meta)
    make_q = lambda alpha, **p: LGBMRegressor(objective="quantile", alpha=alpha, **LGB_BASE, **p)  # noqa: E731
    run_quantile("lgbm_quantile_tabular_text", make_q, p_txt, S, tab_cols + txt_cols, group="tabular+text",
                 extra_meta=meta)

    # 4. KNN regression. The training set of each fold contains only earlier films, so all neighbors are past films.
    n_tab = len(tab_cols)
    mk = lambda n_neighbors, weights, w_text: make_knn(n_neighbors, weights, w_text, n_tab, K_txt)  # noqa: E731
    best_knn, tab, g = cv_search(mk, KNN_GRID, *xy(pretest(S), tab_cols + txt_cols), folds,
                                 expand={"n_neighbors": 2, "w_text": 2}, natural=KNN_NATURAL)
    save_search("knn", tab, best_knn, boundary_report(best_knn, g, KNN_NATURAL))
    w_best = tab.groupby("w_text").cv_RMSLE.min()
    print("KNN best cv_RMSLE per text weight:\n" + w_best.round(4).to_string())
    grp = "tabular+text" if best_knn["w_text"] > 0 else "tabular"
    run_point("knn", mk, best_knn, S, tab_cols + txt_cols, group=grp,
              extra_meta={"pca_k": K_txt, "text_method": text_method if best_knn["w_text"] > 0 else ""})

    # 5. Unified evaluation of every model in <predictions>/.
    print()
    evaluate.main()


if __name__ == "__main__":
    main()
