"""Project paths and global parameters. All scripts read their configuration from here.

Every constant below states its reason; constants that were checked empirically point to the output file that
holds the evidence (see also the README sections "Data checks" and "Feature analysis").
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # BoxOfficeForecast/

# ---------- Experiment configuration (overridable by environment variables) ----------
# If BOF_RUN is non-empty, splits, features and outputs go to runs/<BOF_RUN>/; otherwise to data/ and outputs/ (main results).
RUN = os.environ.get("BOF_RUN", "")
TEXT_MODE = os.environ.get("BOF_TEXT", "mpnet")                    # mpnet / tfidf
COMPANY_ONEHOT = os.environ.get("BOF_COMPANY_ONEHOT", "1") == "1"  # one-hot for frequent production companies
INFLATION = os.environ.get("BOF_INFLATION", "1") == "1"            # convert budget and revenue to CPI_REF dollars
# Feature-group selection (scripts/feature_analysis.py). Only the main configuration runs it; the controlled
# experiments in runs/ use the full candidate feature set so that each of them changes exactly one factor.
FEATURE_SELECTION = os.environ.get("BOF_FEATURE_SELECTION", "1") == "1"

DATA = ROOT / "data"
RAW = DATA / "raw"                                   # raw crawl, text-embedding cache, CPI: shared by all experiments
RUN_DIR = ROOT / "runs" / RUN if RUN else None
DATA_OUT = RUN_DIR / "data" if RUN else DATA         # cleaning_log.json, DATA.md
SPLITS = DATA_OUT / "splits"
FEATURES = DATA_OUT / "features"
# Optional isolated feature handoff for experiments; original data/features stays unchanged.
FEATURES = Path(os.environ.get("BOF_FEATURES_DIR", str(FEATURES))).resolve()
OUTPUTS = RUN_DIR / "outputs" if RUN else ROOT / "outputs"
PRED = OUTPUTS / "predictions"
FIG = OUTPUTS / "figures"
ANALYSIS = OUTPUTS / "analysis"                      # feature analysis, data checks, hyperparameter searches

CRAWL_JSONL = RAW / "tmdb_movies.jsonl"              # output of data_retrieval/tmdb_crawler.py

# ---------- Cleaning rules ----------
# Minimum worldwide revenue (nominal USD). Chosen by rolling CV on pre-test films among $1K / $10K / $100K / $1M
# (scripts/data_checks.py -> outputs/analysis/revenue_threshold_val.csv). It also defines the scope of the
# results: films that gross at least this amount worldwide.
MIN_REVENUE = int(os.environ.get("BOF_MIN_REVENUE", "1000000"))
# Budgets below this are not plausible dollar amounts (e.g. "5" for $5M) and are set to missing
# (evidence: outputs/analysis/budget_small_values.csv).
MIN_BUDGET = 1_000
# A film's theatrical run is treated as complete this many days after release. Checked against the first
# digital/physical release date recorded on TMDB (outputs/analysis/run_length.csv).
RUN_COMPLETE_DAYS = 180
# First release year of the crawl. Checked by restricting the training films to later start years
# (outputs/analysis/start_year_val.csv).
START_YEAR = 1980
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

# ---------- Feature engineering ----------
# An earlier film's revenue counts as "known" HISTORY_LAG_DAYS after its release. Set equal to RUN_COMPLETE_DAYS:
# total revenue is only final once the run is complete. This is a leakage-safety rule, not a tuned value;
# its sensitivity is reported in outputs/analysis/constant_sensitivity.csv.
HISTORY_LAG_DAYS = 180
# The constants below were compared in outputs/analysis/constant_sensitivity.csv (rolling CV, pre-test films only).
TOP_CAST = 3                 # lead actors = the TOP_CAST cast members with the smallest billing order
TOP_COMPANIES = 30           # production-company one-hot uses the most frequent companies in the training set
TOP_LANGUAGES = 10           # original-language one-hot uses the most frequent languages in the training set
HIST_STATS = ("mean", "max")  # statistics of past-film log revenue per entity (plus the past-film count)

# ---------- Model selection ----------
# Rolling-origin cross-validation over the pre-test period: N_FOLDS consecutive validation windows, each the size of
# the test set, the last of which is exactly the validation split; each fold trains on all films before its window.
N_FOLDS = 3
SEED = 441
N_JOBS = max(1, (os.cpu_count() or 2) - 2)           # parallel model fits during the searches

# ---------- Inflation adjustment ----------
CPI_CSV = RAW / "CPIAUCSL.csv"   # FRED CPIAUCSL: CPI-U, 1982-84=100, seasonally adjusted, monthly
CPI_REF = "2026-10-01"           # reference month (latest CPI month before collection)


def git_commit():
    """Current Git commit for result manifests, or "unknown" outside a Git checkout (e.g. a ZIP download)."""
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
