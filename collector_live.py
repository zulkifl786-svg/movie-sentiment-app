import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from supabase import create_client

load_dotenv(Path(__file__).parent / "file.env")

TMDB_TOKEN = os.environ["TMDB_READ_ACCESS_TOKEN"]
SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ.get("SUPABASE_KEY") or os.environ["SUPABASE_SECRET_KEY"]

HEADERS = {"Authorization": f"Bearer {TMDB_TOKEN}", "accept": "application/json"}
session = requests.Session()
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

QUERIES = [
    {"sort_by": "popularity.desc", "vote_average.lte": 5, "vote_count.gte": 100},
    {"sort_by": "popularity.desc", "vote_average.gte": 5, "vote_average.lte": 6.5, "vote_count.gte": 200},
    {"sort_by": "vote_count.desc", "vote_average.gte": 6.5, "vote_count.gte": 500},
]
PAGES_PER_QUERY = 4
MAX_REVIEW_PAGES = 5


def fetch(endpoint, params=None):
    url = f"https://api.themoviedb.org/3/{endpoint}"
    for attempt in range(4):
        try:
            r = session.get(url, headers=HEADERS, params=params, timeout=(10, 30))
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.exceptions.RequestException(str(r.status_code))
            r.raise_for_status()
            time.sleep(0.3)
            return r.json()
        except requests.exceptions.RequestException:
            if attempt == 3:
                return {}
            time.sleep(2 ** (attempt + 1))


def get_movies():
    movies = fetch("trending/movie/week").get("results", [])
    for query in QUERIES:
        for page in random.sample(range(1, 26), PAGES_PER_QUERY):
            movies.extend(fetch("discover/movie", {**query, "page": page}).get("results", []))
    return list({m["id"]: m for m in movies}.values())


def label_for(rating):
    if rating >= 7:
        return "Positive"
    if rating <= 4:
        return "Negative"
    return "Neutral"


def existing_ids(ids):
    found = set()
    for start in range(0, len(ids), 100):
        chunk = ids[start:start + 100]
        rows = supabase.table("tmdb_reviews").select("review_id").in_("review_id", chunk).execute().data
        found.update(r["review_id"] for r in rows)
    return found


def main():
    now = datetime.now(timezone.utc).isoformat()
    movies = get_movies()
    print(f"Movies to check: {len(movies)}")

    records = {}
    for movie in movies:
        first = fetch(f"movie/{movie['id']}/reviews")
        reviews = first.get("results", [])
        for page in range(2, min(first.get("total_pages", 1), MAX_REVIEW_PAGES) + 1):
            reviews.extend(fetch(f"movie/{movie['id']}/reviews", {"page": page}).get("results", []))

        for review in reviews:
            rating = (review.get("author_details") or {}).get("rating")
            content = (review.get("content") or "").strip()
            if rating is None or not content:
                continue
            records[review["id"]] = {
                "review_id": review["id"],
                "movie_id": movie["id"],
                "movie_title": movie.get("title") or "Unknown Movie",
                "author": review.get("author"),
                "review_text": content,
                "rating": rating,
                "sentiment_label": label_for(rating),
                "label_source": "rating_derived",
                "review_created_at": review.get("created_at"),
                "review_updated_at": review.get("updated_at"),
                "first_seen_at": now,
                "last_seen_at": now,
                "raw_json": review,
            }

    known = existing_ids(list(records))
    new_rows = [row for rid, row in records.items() if rid not in known]

    for start in range(0, len(new_rows), 50):
        supabase.table("tmdb_reviews").insert(new_rows[start:start + 50]).execute()

    counts = {}
    for row in new_rows:
        counts[row["sentiment_label"]] = counts.get(row["sentiment_label"], 0) + 1

    print(f"Rated reviews found: {len(records)}")
    print(f"New reviews added: {len(new_rows)}")
    print(f"New by label: {counts}")


if __name__ == "__main__":
    main()