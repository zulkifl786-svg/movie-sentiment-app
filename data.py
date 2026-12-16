import os

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

from api.preprocessor import clean_text

from pathlib import Path
load_dotenv(Path(__file__).parent / "file.env")

def fetch_reviews():
    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    rows, start, step = [], 0, 1000
    while True:
        batch = (
            client.table("tmdb_reviews")
            .select("review_text,rating")
            .range(start, start + step - 1)
            .execute()
            .data
        )
        rows.extend(batch)
        if len(batch) < step:
            break
        start += step
    return pd.DataFrame(rows).rename(columns={"review_text": "content"})


def to_label(rating):
    if rating <= 4:
        return "Negative"
    if rating < 7:
        return "Neutral"
    return "Positive"


def load_dataset():
    df = fetch_reviews()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating", "content"])
    df["text"] = df["content"].apply(clean_text)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset="text")
    df["label"] = df["rating"].apply(to_label)
    return df[["text", "label"]].reset_index(drop=True)
 
if __name__ == "__main__":
    df = load_dataset()
    print(df.shape)
    print(df["label"].value_counts())
    print(df.head())