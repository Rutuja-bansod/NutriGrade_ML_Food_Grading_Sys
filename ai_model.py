"""TF-IDF content based recommender that suggests healthier alternatives."""
import os
import pickle
import re

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.environ.get("DATASET_PATH", os.path.join(BASE_DIR, "data", "products.csv"))
VECTORIZER_PATH = os.environ.get("VECTORIZER_PATH", os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl"))

COLUMNS = [
    "code",
    "product_name",
    "product_name_clean",
    "ingredients_text_clean",
    "nutriscore_filled_n",
    "allergens",
    "allergens_en",
]

# upper bound of the nutriscore value for each grade (lower score = healthier)
GRADE_LIMITS = [(-1, "A"), (2, "B"), (10, "C"), (18, "D")]
LAST_GRADE = "E"


def normalize_barcode(value):
    """Return the barcode as a digit string without the '.0' left by float parsing."""
    if value is None or pd.isna(value):
        return None
    text = re.sub(r"\.0+$", "", str(value).strip())
    digits = re.sub(r"\D", "", text)
    return digits.lstrip("0") or None


def grade_from_score(score):
    if score is None or pd.isna(score):
        return None
    for limit, grade in GRADE_LIMITS:
        if score <= limit:
            return grade
    return LAST_GRADE


def to_float(value):
    try:
        return None if pd.isna(value) else float(value)
    except (TypeError, ValueError):
        return None


def to_str(value):
    return None if pd.isna(value) else str(value)


class Recommender:
    def __init__(self, dataset_path=DATASET_PATH, vectorizer_path=VECTORIZER_PATH):
        df = pd.read_csv(dataset_path, usecols=COLUMNS, dtype={"code": str})
        df["code"] = df["code"].map(normalize_barcode)
        df["nutriscore_filled_n"] = pd.to_numeric(df["nutriscore_filled_n"], errors="coerce")
        df["combined_text"] = (
            df["product_name_clean"].fillna("") + " " + df["ingredients_text_clean"].fillna("")
        )
        # english allergen list if present, otherwise the original one
        df["allergen_text"] = df["allergens_en"].fillna(df["allergens"]).replace("", pd.NA)
        self.df = df

        with open(vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)

        # rows are l2 normalised, so a dot product is the cosine similarity
        self.matrix = self.vectorizer.transform(df["combined_text"]).tocsr()
        self.scores = df["nutriscore_filled_n"].to_numpy()
        self.codes = df["code"].to_numpy()

    def _describe(self, idx, similarity=None):
        row = self.df.iloc[idx]
        item = {
            "name": to_str(row["product_name"]),
            "code": row["code"],
            "nutriscore": to_float(row["nutriscore_filled_n"]),
            "nutrigrade": grade_from_score(row["nutriscore_filled_n"]),
            "allergens": to_str(row["allergen_text"]),
        }
        if similarity is not None:
            item["similarity"] = round(float(similarity), 3)
        return item

    def recommend(self, barcode, top_n=4):
        """Return (product, recommendations). product is None if the barcode is unknown."""
        barcode = normalize_barcode(barcode)
        if not barcode:
            return None, []

        matches = np.flatnonzero(self.codes == barcode)
        if matches.size == 0:
            return None, []
        idx = matches[0]

        base_score = self.scores[idx]
        product = self._describe(idx)
        if np.isnan(base_score):
            return product, []

        similarity = (self.matrix @ self.matrix[idx].T).toarray().ravel()
        with np.errstate(invalid="ignore"):
            healthier = self.scores < base_score  # NaN scores compare as False
        healthier &= self.codes != barcode

        candidates = np.flatnonzero(healthier)
        ranked = candidates[np.argsort(-similarity[candidates])]

        picked, seen = [], set()
        for i in ranked:
            if self.codes[i] in seen:
                continue
            seen.add(self.codes[i])
            picked.append(self._describe(i, similarity[i]))
            if len(picked) == top_n:
                break
        return product, picked
