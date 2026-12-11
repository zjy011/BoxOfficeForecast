"""Run every step after the TMDB crawl, in order. Each step's output goes to outputs/logs/<step>.log.

Usage: python run_pipeline.py --jobs 4
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FEATURES = ROOT / "outputs" / "features_v2" / "features"
LOGS = ROOT / "outputs" / "logs"


def steps(jobs):
    j = ["--jobs", str(jobs)]
    tabular, within2x, residual = "outputs/tabular_features_v2", "outputs/stage3_within2x", "outputs/stage4_residual"
    # (name, command, uses the final feature set)
    return [
        ("build_dataset", ["data_retrieval/build_dataset.py"], False),
        ("feature_engineering", ["scripts/feature_engineering.py"], False),
        ("data_checks", ["scripts/data_checks.py"], False),
        ("feature_analysis", ["scripts/feature_analysis.py"], False),
        ("improve_features", ["scripts/improve_features.py", *j, "--output-dir", "outputs/features_v2"], False),
        ("optimize_tabular", ["scripts/optimize_tabular.py", *j, "--output-dir", tabular], True),
        ("text_and_knn", ["scripts/text_and_knn.py", *j, "--tabular-dir", tabular,
                          "--output-dir", "outputs/stage4_features_v2"], True),
        ("optimize_within2x", ["scripts/optimize_within2x.py", *j, "--base-dir", tabular,
                               "--output-dir", within2x], True),
        ("residual_correction", ["scripts/residual_correction.py", "--tabular-dir", tabular,
                                 "--stage3-dir", within2x, "--output-dir", residual], True),
        ("statistical_comparison", ["scripts/statistical_comparison.py",
                                    "--output-dir", "outputs/statistical_comparison"], False),
        ("budget_availability", ["scripts/budget_availability.py"], False),
        ("budget_free_model", ["scripts/budget_free_model.py", *j], False),
        ("error_analysis", ["scripts/error_analysis.py"], False),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)

    summary = []
    for name, cmd, uses_final_features in steps(args.jobs):
        env = {k: v for k, v in os.environ.items() if k != "BOF_FEATURES_DIR"}
        env["PYTHONUNBUFFERED"] = "1"
        if uses_final_features:
            env["BOF_FEATURES_DIR"] = str(FEATURES)

        print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)
        start = time.perf_counter()
        with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        summary.append({"step": name, "command": " ".join(cmd), "exit_code": result.returncode,
                        "seconds": round(time.perf_counter() - start, 1)})
        (LOGS / "pipeline_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if result.returncode != 0:
            sys.exit(f"{name} failed; see outputs/logs/{name}.log")
    print("All steps completed.")


if __name__ == "__main__":
    main()
