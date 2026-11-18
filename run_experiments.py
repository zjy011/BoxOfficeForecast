"""Run the main configuration and the controlled experiments: each run executes build_dataset.py and the scripts in
scripts/, writing data and outputs to runs/<name>/ (main: data/ and outputs/) and the console output of every step
to <outputs>/logs/.

Controlled experiments r1-r4 each change one factor relative to r0_baseline and use all candidate features (no
feature selection), so that each differs from r0 in exactly one factor. The main configuration combines r1-r4 and
additionally runs the data checks, the feature analysis (feature-group selection) and the extension experiments.

Usage:
    python run_experiments.py                   # run everything
    python run_experiments.py r0_baseline main  # run only the named runs
Afterwards run python compare_runs.py to produce outputs/experiments_summary.md.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

BASE = {"BOF_TEXT": "tfidf", "BOF_COMPANY_ONEHOT": "0", "BOF_INFLATION": "0", "BOF_MIN_REVENUE": "1000",
        "BOF_FEATURE_SELECTION": "0"}
RUNS = {
    "r0_baseline":       ({}, "Baseline configuration: TF-IDF text, minimum revenue $1,000, no company one-hot, "
                              "nominal dollars, all candidate features"),
    "r1_mpnet":          ({"BOF_TEXT": "mpnet"}, "Text features from all-mpnet-base-v2 sentence embeddings"),
    "r2_company_onehot": ({"BOF_COMPANY_ONEHOT": "1"}, "Add one-hot for the 30 most frequent production companies"),
    "r3_inflation":      ({"BOF_INFLATION": "1"}, "Convert budget and revenue to 2026-10 dollars using release-month CPI"),
    "r4_minrev_1m":      ({"BOF_MIN_REVENUE": "1000000"}, "Raise minimum revenue to $1,000,000"),
    "main":              ({"BOF_TEXT": "mpnet", "BOF_COMPANY_ONEHOT": "1", "BOF_INFLATION": "1",
                           "BOF_MIN_REVENUE": "1000000", "BOF_FEATURE_SELECTION": "1"},
                          "Main configuration: r1-r4 combined, plus feature-group selection"),
}
RUN_STEPS = ["data_retrieval/build_dataset.py", "scripts/feature_engineering.py", "scripts/tabular_models.py",
             "scripts/text_and_knn.py"]
MAIN_STEPS = ["data_retrieval/build_dataset.py", "scripts/feature_engineering.py", "scripts/data_checks.py",
              "scripts/feature_analysis.py", "scripts/tabular_models.py", "scripts/text_and_knn.py",
              "scripts/extensions.py"]


def run(name):
    overrides, desc = RUNS[name]
    env = {**os.environ, **BASE, **overrides, "BOF_RUN": "" if name == "main" else name, "PYTHONUNBUFFERED": "1"}
    print(f"=== {name}: {desc}", flush=True)
    run_dir = ROOT / "outputs" if name == "main" else ROOT / "runs" / name
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for step in MAIN_STEPS if name == "main" else RUN_STEPS:
        with open(log_dir / (Path(step).stem + ".log"), "w", encoding="utf-8") as log:
            subprocess.run([sys.executable, step], cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        print(f"    {step} done", flush=True)
    (run_dir / "RUN.txt").write_text(f"{name}\n{desc}\n{ {**BASE, **overrides} }\n", encoding="utf-8")


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(RUNS)):
        run(n)
