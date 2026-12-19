"""Flask API for the NutriScore barcode recommender."""
import os

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from ai_model import Recommender

DEFAULT_TOP_N = 4
MAX_TOP_N = 20

app = Flask(__name__)
CORS(app, origins=os.environ.get("CORS_ORIGINS", "*").split(","))

recommender = Recommender()


def error(message, status, **extra):
    return jsonify({"status": "error", "message": message, **extra}), status


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    barcode = str(data.get("barcode", "")).strip()
    if not barcode:
        return error("barcode is required", 400)

    try:
        top_n = int(data.get("top_n", DEFAULT_TOP_N))
    except (TypeError, ValueError):
        return error("top_n must be an integer", 400)
    top_n = max(1, min(top_n, MAX_TOP_N))

    product, recommendations = recommender.recommend(barcode, top_n)
    if product is None:
        return error("Product not found", 404, barcode=barcode)

    return jsonify({
        "status": "success",
        "input_barcode": barcode,
        "product": product,
        "recommendations": recommendations,
    })


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
