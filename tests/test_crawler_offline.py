"""Offline tests: use mocked TMDB responses to check the crawler's paging, stop rule, resume logic and field
parsing, and build_dataset's reading of crawled data.

Run: python -m pytest tests/ -q     (or python tests/test_crawler_offline.py)
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_retrieval"))

import tmdb_crawler  # noqa: E402
from build_dataset import load_crawl  # noqa: E402
from src.schema import normalize_record  # noqa: E402


def fake_detail(mid, revenue):
    return {
        "id": mid, "imdb_id": f"tt{mid:07d}", "title": f"Movie {mid}", "original_title": f"Movie {mid}",
        "release_date": "2019-05-03", "budget": 5_000_000, "revenue": revenue, "runtime": 101,
        "status": "Released", "original_language": "en", "popularity": 12.3, "vote_count": 100, "vote_average": 6.5,
        "genres": [{"id": 28, "name": "Action"}], "homepage": "", "tagline": "It's on.", "overview": "A plot.",
        "belongs_to_collection": {"id": 9, "name": "Movie Collection"},
        "production_companies": [{"id": 1, "name": "Studio A", "logo_path": None, "origin_country": "US"}],
        "production_countries": [{"iso_3166_1": "US", "name": "United States of America"}],
        "spoken_languages": [{"iso_639_1": "en", "name": "English"}],
        "credits": {"cast": [{"id": 10 + k, "name": f"Actor {k}", "order": k} for k in range(20)],
                    "crew": [{"id": 1, "name": "Dir", "job": "Director"},
                             {"id": 2, "name": "Wri", "job": "Screenplay"},
                             {"id": 3, "name": "Pro", "job": "Producer"}]},
        "keywords": {"keywords": [{"id": 1, "name": "hero"}]},
        "external_ids": {"imdb_id": f"tt{mid:07d}"},
    }


class FakeResp:
    def __init__(self, payload, status=200):
        self._p, self.status_code, self.headers = payload, status, {}

    def json(self):
        return self._p

    def raise_for_status(self):
        pass


class FakeSession:
    """Two discover pages per month: page 1 has revenue > 0, page 2 has only zero revenue (crawling should stop after page 2)."""
    def __init__(self):
        self.headers, self.calls = {}, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        if url.endswith("/discover/movie"):
            month = int(params["primary_release_date.gte"][5:7])
            page = params["page"]
            ids = [month * 100 + page * 10 + k for k in range(3)]
            return FakeResp({"results": [{"id": i} for i in ids], "total_pages": 5})
        mid = int(url.rsplit("/", 1)[1])
        page = (mid % 100) // 10
        return FakeResp(fake_detail(mid, 1_000_000 if page == 1 else 0))


def test_crawl_and_resume():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "m.jsonl"
        sess = FakeSession()
        client = tmdb_crawler.TMDBClient(token="x", min_interval=0, session=sess)
        n1 = tmdb_crawler.crawl(client, out, 2019, 2019, max_pages=5)
        assert n1 == 12 * 2 * 3                                  # 2 pages x 3 films per month
        disc_pages = [p["page"] for u, p in sess.calls if u.endswith("/discover/movie")]
        assert max(disc_pages) == 2                              # stops after the all-zero page 2
        n2 = tmdb_crawler.crawl(client, out, 2019, 2019, max_pages=5)
        assert n2 == 0                                           # resume: nothing is fetched twice
        recs = load_crawl(out)
        assert len(recs) == n1 and str(recs[0]["snapshot_date"]) == recs[0]["snapshot_date"][:10]


def test_normalize_tmdb_json():
    r = normalize_record(fake_detail(42, 123), "2026-11-01")
    assert r["tmdb_id"] == 42 and r["imdb_id"] == "tt0000042"
    assert r["genres"] == ["Action"] and r["collection_id"] == 9 and r["collection_name"] == "Movie Collection"
    assert len(r["cast_top"]) == 15 and r["cast_num"] == 20
    assert r["directors"][0] == {"id": 1, "name": "Dir"} and r["writers"][0]["name"] == "Wri"
    assert r["producers"][0]["name"] == "Pro" and r["keywords"] == ["hero"]
    assert r["snapshot_date"] == "2026-11-01"


if __name__ == "__main__":
    test_crawl_and_resume()
    test_normalize_tmdb_json()
    print("ok")
