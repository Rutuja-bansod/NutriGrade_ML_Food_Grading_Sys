"""Offline evaluation of the recommender on a random sample of products.

Reports precision@k, MRR, average similarity and the nutriscore improvement of
the nearest neighbours. Everything printed is computed from the sampled run.
"""
import argparse
import os
import pickle
from collections import Counter

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load(data_path, vectorizer_path):
    df = pd.read_csv(data_path, low_memory=False)
    df["nutriscore_filled_n"] = pd.to_numeric(df["nutriscore_filled_n"], errors="coerce")
    df = df[df["nutriscore_filled_n"].notna()].reset_index(drop=True)
    text = df["product_name_clean"].fillna("") + " " + df["ingredients_text_clean"].fillna("")
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
    return df, vectorizer.transform(text).tocsr()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.path.join(BASE_DIR, "data", "products.csv"))
    parser.add_argument("--vectorizer", default=os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl"))
    parser.add_argument("--samples", type=int, default=1000, help="number of query products")
    parser.add_argument("--k", type=int, default=5, help="neighbours used for precision and similarity")
    parser.add_argument("--mrr-depth", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.3, help="minimum cosine similarity")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df, matrix = load(args.data, args.vectorizer)
    scores = df["nutriscore_filled_n"].to_numpy()
    grades = df["nutrigrade_filled_n"].to_numpy()

    rng = np.random.default_rng(args.seed)
    queries = rng.choice(len(df), size=min(args.samples, len(df)), replace=False)

    precision, rr, sim_mean, sim_min, sim_max = [], [], [], [], []
    gains, healthier, transitions = [], 0, Counter()

    for q in queries:
        sims = (matrix @ matrix[q].T).toarray().ravel()
        sims[q] = -1  # leave the query itself out
        order = np.argsort(-sims)[: max(args.k, args.mrr_depth)]

        top_k = order[: args.k]
        ok = (sims[top_k] >= args.threshold) & (scores[top_k] < scores[q])
        precision.append(ok.mean())

        sim_mean.append(sims[top_k].mean())
        sim_min.append(sims[top_k].min())
        sim_max.append(sims[top_k].max())

        rank_score = 0.0
        for rank, i in enumerate(order[: args.mrr_depth], start=1):
            if sims[i] >= args.threshold and scores[i] < scores[q]:
                rank_score = 1 / rank
                break
        rr.append(rank_score)

        for i in top_k:
            if sims[i] < args.threshold:
                continue
            gain = scores[q] - scores[i]
            gains.append(gain)
            if gain > 0:
                healthier += 1
                transitions[f"{grades[q]} -> {grades[i]}"] += 1

    total_recs = len(queries) * args.k
    print(f"queries evaluated      : {len(queries)}")
    print(f"similarity threshold   : {args.threshold}")
    print(f"precision@{args.k}           : {np.mean(precision):.3f}")
    print(f"MRR (top {args.mrr_depth})          : {np.mean(rr):.3f}")
    print(f"avg similarity (top {args.k})  : {np.mean(sim_mean):.3f}")
    print(f"min / max similarity   : {np.min(sim_min):.3f} / {np.max(sim_max):.3f}")
    if gains:
        print(f"avg nutriscore gain    : {np.mean(gains):.2f}")
    print(f"healthier neighbours   : {healthier / total_recs * 100:.1f}%")
    print("most common grade changes:")
    for change, count in transitions.most_common(10):
        print(f"  {change}: {count}")


if __name__ == "__main__":
    main()
