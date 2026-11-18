"""TMDB data collection.

Modes:
  1. default: call /discover/movie month by month (sorted by revenue, theatrical releases only: release_type 2|3), then
     /movie/{id}?append_to_response=credits,keywords,external_ids,release_dates for every film; each result is appended
     with its collection time to a JSONL file, so crawling can be interrupted and resumed;
  2. --budget-history: /movie/{id}/changes for every test film with a budget, to check whether the budget was entered
     before release (extension E6);
  3. --credit-history N: /movie/{id}/changes of the cast, crew and homepage fields for a random sample of N test films,
     to check whether these collection-time values existed before release (extension E7);
  4. --stop-rule-check N: re-crawl N randomly chosen months without the per-month stop rule, to estimate how many films
     with revenue the stop rule missed (README, "Data checks");
  5. --revenue-history N: /movie/{id}/changes of the revenue field during the first 540 days after release for a
     random sample of N validation films, to check how much revenue still changes after RUN_COMPLETE_DAYS
     (README, "Data checks"; validation films are used so that the check does not look at the test set).

Usage (put the token in .env at the project root as TMDB_API_TOKEN=..., or set TMDB_API_TOKEN / TMDB_API_KEY):
    python data_retrieval/tmdb_crawler.py --start-year 1980 --end-year 2026
    python data_retrieval/tmdb_crawler.py --months 2023-01            # crawl only the given months (trial run)
    python data_retrieval/tmdb_crawler.py --budget-history
    python data_retrieval/tmdb_crawler.py --credit-history 300
    python data_retrieval/tmdb_crawler.py --stop-rule-check 12
    python data_retrieval/tmdb_crawler.py --revenue-history 300

This project's data were collected with this script on 2026-11-17; offline tests are in tests/test_crawler_offline.py.
"""
import argparse
import datetime as dt
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

API = "https://api.themoviedb.org/3"
DETAIL_APPEND = "credits,keywords,external_ids,release_dates"


class TMDBClient:
    def __init__(self, token=None, api_key=None, min_interval=0.03, session=None):
        self.session = session or requests.Session()
        self.params = {}
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        elif api_key:
            self.params["api_key"] = api_key
        else:
            raise SystemExit("Set TMDB_API_TOKEN or TMDB_API_KEY (environment variable or .env)")
        self.session.headers["accept"] = "application/json"
        self.min_interval = min_interval
        self._last = 0.0
        self._lock = threading.Lock()

    def get(self, path, **params):
        for attempt in range(6):
            with self._lock:                                   # minimum request interval shared by all threads
                wait = self.min_interval - (time.time() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
            try:
                r = self.session.get(API + path, params={**self.params, **params}, timeout=30)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429:                       # rate limit exceeded
                time.sleep(float(r.headers.get("Retry-After", 2 ** attempt)))
                continue
            if r.status_code == 404:
                return None
            if r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"Request failed repeatedly: {path} {params}")


def month_windows(start_year, end_year):
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            first = dt.date(y, m, 1)
            last = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1))
            yield first.isoformat(), last.isoformat()


def discover_page(client, lo, hi, page):
    return client.get("/discover/movie", **{
        "primary_release_date.gte": lo, "primary_release_date.lte": hi,
        "sort_by": "revenue.desc", "with_release_type": "2|3",
        "include_adult": "false", "language": "en-US", "page": page})


def fetch_detail(client, mid):
    return client.get(f"/movie/{mid}", language="en-US", append_to_response=DETAIL_APPEND)


def load_done_ids(path):
    """Return {collected id: revenue}, used to resume crawling."""
    done = {}
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    m = json.loads(line)
                    done[m["id"]] = m.get("revenue") or 0
                except (json.JSONDecodeError, KeyError):
                    pass
    return done


def crawl(client, out_path, start_year, end_year, max_pages=20, stop_after_zero_pages=1, months=None, workers=8):
    """Discover films month by month and fetch their details.

    Stop rule: discover is sorted by revenue (descending), so once every film on a page has revenue 0, later pages
    should contain only films without revenue; a month stops after stop_after_zero_pages such pages.
    How many films this rule misses is estimated with --stop-rule-check.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(out_path)
    n_new = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for lo, hi in month_windows(start_year, end_year):
            if months and lo[:7] not in months:
                continue
            if lo > dt.date.today().isoformat():
                break
            zero_pages = 0
            for page in range(1, max_pages + 1):
                res = discover_page(client, lo, hi, page)
                if not res or not res.get("results"):
                    break
                page_has_revenue = False
                todo = []
                for item in res["results"]:
                    mid = item["id"]
                    if mid in done:
                        page_has_revenue |= done[mid] > 0
                    else:
                        todo.append(mid)
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    details = list(ex.map(lambda mid: fetch_detail(client, mid), todo))
                for mid, det in zip(todo, details):
                    if det is None:
                        continue
                    det["_crawled_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
                    fout.write(json.dumps(det, ensure_ascii=False) + "\n")
                    done[mid] = det.get("revenue") or 0
                    n_new += 1
                    page_has_revenue |= done[mid] > 0
                fout.flush()
                zero_pages = 0 if page_has_revenue else zero_pages + 1
                if zero_pages >= stop_after_zero_pages or page >= res.get("total_pages", 1):
                    break
            print(f"{lo[:7]}: {n_new} new records so far", flush=True)
    return n_new


def stop_rule_check(client, months, out_path, crawl_path=config.CRAWL_JSONL, max_pages=20, workers=8):
    """For each month, walk every discover page (up to max_pages) without the stop rule and record the revenue of
    every film (from the main crawl when it is there, otherwise from a fresh detail request).
    Writes one JSON line per film: month, page, id, revenue, whether the film is in the main crawl."""
    done = load_done_ids(crawl_path)
    with open(out_path, "w", encoding="utf-8") as fout:
        for month in months:
            y, m = map(int, month.split("-"))
            lo, hi = next((a, b) for a, b in month_windows(y, y) if a[:7] == month)
            for page in range(1, max_pages + 1):
                res = discover_page(client, lo, hi, page)
                if not res or not res.get("results"):
                    break
                ids = [it["id"] for it in res["results"]]
                new = [i for i in ids if i not in done]
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    det = dict(zip(new, ex.map(lambda mid: fetch_detail(client, mid), new)))
                for i in ids:
                    in_crawl = i in done
                    rev = done[i] if in_crawl else ((det.get(i) or {}).get("revenue") or 0)
                    fout.write(json.dumps({"month": month, "page": page, "id": i, "revenue": rev,
                                           "in_main_crawl": in_crawl}) + "\n")
                if page >= res.get("total_pages", 1):
                    break
            print(f"stop-rule check {month}: done", flush=True)


def _field_changes(client, mid, start, end, keys):
    """All edits of the given fields within [start, end] as {key: [(time, action, value), ...]};
    /movie/{id}/changes covers at most 14 days per query."""
    out, cur = {k: [] for k in keys}, start
    while cur <= end:
        stop = min(cur + dt.timedelta(days=13), end)
        res = client.get(f"/movie/{mid}/changes", start_date=cur.isoformat(), end_date=stop.isoformat()) or {}
        for ch in res.get("changes", []):
            if ch.get("key") in out:
                out[ch["key"]] += [(it.get("time", ""), it.get("action", ""), it.get("value"))
                                   for it in ch.get("items", [])]
        cur = stop + dt.timedelta(days=1)
    return {k: sorted(v, key=lambda t: t[0]) for k, v in out.items()}


def _windows(rd, days_before, days_after):
    r = dt.date.fromisoformat(rd)
    return (r - dt.timedelta(days=days_before), r - dt.timedelta(days=1)), \
           (r, min(r + dt.timedelta(days=days_after), dt.date.today()))


def budget_history(client, films, out_path, days_before=365, days_after=365, workers=16):
    """Check whether the budget was entered on TMDB before release.

    films: [(tmdb_id, release_date 'YYYY-MM-DD', current budget)]. For each film, query all budget edits in
      - the pre-release window [release - days_before, release - 1], and
      - the post-release window [release, release + days_after].
    Writes one JSON line per film; classification is done in scripts/extensions.py (E6).
    """
    done = set()
    if Path(out_path).exists():
        done = {json.loads(line)["id"] for line in open(out_path, encoding="utf-8")}
    todo = [f for f in films if f[0] not in done]

    def one(f):
        mid, rd, budget = f
        (a, b), (c, d) = _windows(rd, days_before, days_after)
        pre = [(t, v) for t, _, v in _field_changes(client, mid, a, b, ["budget"])["budget"]]
        post = [(t, v) for t, _, v in _field_changes(client, mid, c, d, ["budget"])["budget"]]
        return {"id": mid, "release_date": rd, "budget_now": budget, "pre_release_changes": pre,
                "post_release_changes": post}

    with open(out_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        for k, rec in enumerate(ex.map(one, todo), 1):
            fout.write(json.dumps(rec) + "\n")
            if k % 100 == 0:
                fout.flush()
                print(f"budget history: {k}/{len(todo)}", flush=True)


def revenue_history(client, films, out_path, days_after=540, workers=16):
    """films: [(tmdb_id, release_date, current nominal revenue)]. Writes all revenue edits in
    [release, release + days_after] as [(time, value), ...] per film."""
    done = set()
    if Path(out_path).exists():
        done = {json.loads(line)["id"] for line in open(out_path, encoding="utf-8")}
    todo = [f for f in films if f[0] not in done]

    def one(f):
        mid, rd, revenue = f
        r = dt.date.fromisoformat(rd)
        ch = _field_changes(client, mid, r, min(r + dt.timedelta(days=days_after), dt.date.today()), ["revenue"])
        return {"id": mid, "release_date": rd, "revenue_now": revenue,
                "changes": [(t, v) for t, _, v in ch["revenue"]]}

    with open(out_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        for k, rec in enumerate(ex.map(one, todo), 1):
            fout.write(json.dumps(rec) + "\n")
            if k % 50 == 0:
                fout.flush()
                print(f"revenue history: {k}/{len(todo)}", flush=True)


CREDIT_KEYS = ["cast", "crew", "homepage"]


def credit_history(client, films, out_path, days_before=365, days_after=365, workers=16):
    """Count edits of cast, crew and homepage before and after release (extension E7).

    films: [(tmdb_id, release_date)]. Writes one JSON line per film with, for each key, the number of
    "added" / "deleted" / "updated" edits in the pre- and post-release windows (values are not stored)."""
    done = set()
    if Path(out_path).exists():
        done = {json.loads(line)["id"] for line in open(out_path, encoding="utf-8")}
    todo = [f for f in films if f[0] not in done]

    def count(changes):
        out = {}
        for k, items in changes.items():
            for _, action, _ in items:
                out[f"{k}_{action}"] = out.get(f"{k}_{action}", 0) + 1
        return out

    def one(f):
        mid, rd = f
        (a, b), (c, d) = _windows(rd, days_before, days_after)
        return {"id": mid, "release_date": rd,
                "pre": count(_field_changes(client, mid, a, b, CREDIT_KEYS)),
                "post": count(_field_changes(client, mid, c, d, CREDIT_KEYS))}

    with open(out_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        for k, rec in enumerate(ex.map(one, todo), 1):
            fout.write(json.dumps(rec) + "\n")
            if k % 50 == 0:
                fout.flush()
                print(f"credit history: {k}/{len(todo)}", flush=True)


def load_dotenv(path=config.ROOT / ".env"):
    """Read .env at the project root (one KEY=VALUE per line) without overriding existing environment variables. .env is in .gitignore."""
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=config.START_YEAR)
    ap.add_argument("--end-year", type=int, default=dt.date.today().year)
    ap.add_argument("--out", default=str(config.CRAWL_JSONL))
    ap.add_argument("--max-pages", type=int, default=20)
    ap.add_argument("--months", default="", help="crawl only these months, comma-separated, e.g. 2023-01,2023-02 (trial run)")
    ap.add_argument("--budget-history", action="store_true")
    ap.add_argument("--credit-history", type=int, default=0, metavar="N")
    ap.add_argument("--stop-rule-check", type=int, default=0, metavar="N")
    ap.add_argument("--revenue-history", type=int, default=0, metavar="N")
    args = ap.parse_args()
    load_dotenv()
    client = TMDBClient(os.environ.get("TMDB_API_TOKEN"), os.environ.get("TMDB_API_KEY"))
    if args.budget_history or args.credit_history:
        import pandas as pd
        te = pd.read_csv(config.SPLITS / "test_raw.csv", usecols=["tmdb_id", "release_date", "budget_nominal"])
        if args.budget_history:
            t = te[te["budget_nominal"].notna()]
            films = [(int(r.tmdb_id), str(r.release_date)[:10], float(r.budget_nominal)) for r in t.itertuples()]
            budget_history(client, films, config.RAW / "budget_history.jsonl")
        if args.credit_history:
            t = te.sample(n=min(args.credit_history, len(te)), random_state=config.SEED)
            films = [(int(r.tmdb_id), str(r.release_date)[:10]) for r in t.itertuples()]
            credit_history(client, films, config.RAW / "credit_history.jsonl")
    elif args.revenue_history:
        import pandas as pd
        va = pd.read_csv(config.SPLITS / "val_raw.csv", usecols=["tmdb_id", "release_date", "revenue_nominal"])
        t = va.sample(n=min(args.revenue_history, len(va)), random_state=config.SEED)
        films = [(int(r.tmdb_id), str(r.release_date)[:10], float(r.revenue_nominal)) for r in t.itertuples()]
        revenue_history(client, films, config.RAW / "revenue_history.jsonl")
    elif args.stop_rule_check:
        all_months = [lo[:7] for lo, _ in month_windows(config.START_YEAR, 2026) if lo <= "2026-05-31"]
        months = sorted(random.Random(config.SEED).sample(all_months, args.stop_rule_check))
        stop_rule_check(client, months, config.RAW / "stop_rule_check.jsonl", max_pages=args.max_pages)
    else:
        months = [m.strip() for m in args.months.split(",") if m.strip()] or None
        crawl(client, args.out, args.start_year, args.end_year, args.max_pages, months=months)


if __name__ == "__main__":
    main()
