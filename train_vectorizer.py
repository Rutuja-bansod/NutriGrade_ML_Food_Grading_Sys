"""Fit the TF-IDF vectorizer on the product dataset and save it as a pickle."""
import argparse
import os
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.path.join(BASE_DIR, "data", "products.csv"))
    parser.add_argument("--out", default=os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl"))
    parser.add_argument("--max-features", type=int, default=30000)
    args = parser.parse_args()

    df = pd.read_csv(args.data, low_memory=False)
    text = df["product_name_clean"].fillna("") + " " + df["ingredients_text_clean"].fillna("")
    print(f"loaded {len(df)} products")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=args.max_features,
        dtype="float32",
    )
    vectorizer.fit(text)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"saved to {args.out} (vocabulary size {len(vectorizer.vocabulary_)})")


if __name__ == "__main__":
    main()
