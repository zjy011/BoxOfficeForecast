"""Budget entry classification used by scripts/budget_availability.py (synthetic edit histories)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.budget_availability as budget_availability


def test_classification_rules(tmp_path, monkeypatch):
    history = [
        # valid value entered before release, later revised
        {"id": 1, "pre_release_changes": [["2022-01-01", 0], ["2022-02-01", 20_000_000]],
         "post_release_changes": [["2022-05-01", 35_000_000]]},
        # only a placeholder 0 before release, real value after release
        {"id": 2, "pre_release_changes": [["2022-01-01", 0]], "post_release_changes": [["2022-06-01", 5_000_000]]},
        # no valid edit in either window
        {"id": 3, "pre_release_changes": [], "post_release_changes": []},
    ]
    (tmp_path / "budget_history.jsonl").write_text("\n".join(json.dumps(h) for h in history) + "\n")
    monkeypatch.setattr(budget_availability.config, "RAW", tmp_path)
    test_raw = pd.DataFrame({"tmdb_id": [1, 2, 3, 4], "title": list("abcd"),
                             "release_date": pd.to_datetime(["2022-03-01"] * 4),
                             "budget_nominal": [35_000_000, 5_000_000, 1_000_000, np.nan]})
    out = budget_availability.classify_budgets(test_raw).set_index("tmdb_id")
    assert list(out.index) == [1, 2, 3]                       # films without a budget are not classified
    assert out.loc[1, "category"] == "entered before release"
    assert out.loc[1, "pre_release_value_nominal"] == 20_000_000
    assert not out.loc[1, "pre_release_value_within_5pct_of_now"]
    assert out.loc[2, "category"] == "entered after release" and np.isnan(out.loc[2, "pre_release_value_nominal"])
    assert out.loc[3, "category"] == "undetermined"
