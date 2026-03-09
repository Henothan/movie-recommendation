"""
MovieLens-1M Recommendation App
BERT4Rec Version (Masked Prediction)
=====================================
✔ Bidirectional Transformer
✔ Masked last-item prediction
✔ Proper index mapping
✔ Stable training + inference
✔ LLM reranking supported
"""

import os
import random
import hashlib
from collections import defaultdict
from evaluation import evaluate
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, session, render_template
from dotenv import load_dotenv
import requests

from movielens_bert4rec import (
    EnhancedBERT4Rec,
    CatalogFeatureBuilder,
    MIN_SEQ_LEN,
    MAX_LEN,
    MASK_PROB
)

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------

MODEL_PATH = "movielens_bert4rec_full.pth"

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "fallback-secret")

DEEPINFRA_API_KEY = os.getenv("DEEPINFRA_API_KEY")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------------
# GLOBAL STATE
# -------------------------------------------------------

MOVIES_DF = None
RATINGS_DF = None
CATALOG = None
MODEL = None

MOVIES_BY_ID = {}
USER_SESSIONS = defaultdict(list)
CACHED_USER_SEQUENCES = None


# -------------------------------------------------------
# LOAD DATA
# -------------------------------------------------------

def load_movielens_data():

    global MOVIES_DF, RATINGS_DF, CATALOG
    global MOVIES_BY_ID, CACHED_USER_SEQUENCES

    base = os.path.dirname(__file__)

    MOVIES_DF = pd.read_csv(
        os.path.join(base, "movies.dat"),
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["MovieID", "Title", "Genres"],
    )

    RATINGS_DF = pd.read_csv(
        os.path.join(base, "ratings.dat"),
        sep="::",
        engine="python",
        names=["UserID", "MovieID", "Rating", "Timestamp"],
    )

    MOVIES_BY_ID = MOVIES_DF.set_index("MovieID").to_dict("index")

    CATALOG = CatalogFeatureBuilder(MOVIES_DF, RATINGS_DF)

    ratings_sorted = RATINGS_DF.sort_values("Timestamp")

    user_groups = (
        ratings_sorted.groupby("UserID")["MovieID"]
        .apply(list)
        .to_dict()
    )

    CACHED_USER_SEQUENCES = {
        uid: seq
        for uid, seq in user_groups.items()
        if len(seq) >= MIN_SEQ_LEN
    }

    print(f"[OK] Loaded {len(MOVIES_DF)} movies")
    print(f"[OK] Loaded {len(RATINGS_DF)} ratings")


# -------------------------------------------------------
# TRAIN MODEL (Masked Training)
# -------------------------------------------------------

def mask_sequence(seq, mask_token):

    labels = seq.clone()

    prob = torch.rand(seq.shape)
    mask = prob < MASK_PROB

    seq[mask] = mask_token
    labels[~mask] = -100

    return seq, labels


def train_model(epochs=5):

    global MODEL

    sequences = list(CACHED_USER_SEQUENCES.values())

    MODEL = EnhancedBERT4Rec(CATALOG).to(device)

    optimizer = torch.optim.Adam(MODEL.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)

    MODEL.train()

    indexed_sequences = []

    for seq in sequences:

        seq = seq[-MAX_LEN:]

        idx_seq = [CATALOG.pid_to_idx[i] for i in seq if i in CATALOG.pid_to_idx]

        if len(idx_seq) >= MIN_SEQ_LEN:
            indexed_sequences.append(idx_seq)

    for epoch in range(epochs):

        random.shuffle(indexed_sequences)
        total_loss = 0

        for seq in indexed_sequences:

            pids = torch.tensor([seq], dtype=torch.long, device=device)

            masked_seq, labels = mask_sequence(
                pids.clone(),
                MODEL.mask_token
            )

            logits = MODEL(masked_seq)

            loss = loss_fn(
                logits.view(-1, CATALOG.num_items + 2),
                labels.view(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1} | Loss {total_loss:.4f}")

    torch.save(MODEL.state_dict(), MODEL_PATH)

    MODEL.eval()

    print("[INFO] Training complete.")


# -------------------------------------------------------
# LOAD OR TRAIN
# -------------------------------------------------------

def load_or_train_model():

    global MODEL

    MODEL = EnhancedBERT4Rec(CATALOG).to(device)

    if os.path.exists(MODEL_PATH):

        print("[INFO] Loading saved model...")
        MODEL.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        MODEL.eval()

    else:

        print("[INFO] No saved model found. Training...")
        train_model(epochs=5)


# -------------------------------------------------------
# SESSION
# -------------------------------------------------------

def get_session_user():

    if "user_id" not in session:

        session["user_id"] = hashlib.sha256(
            str(random.random()).encode()
        ).hexdigest()[:16]

    return session["user_id"]


# -------------------------------------------------------
# RECORD WATCH
# -------------------------------------------------------

@app.route("/watch", methods=["POST"])
def record_watch():

    user_id = get_session_user()

    movie_id = int(request.json.get("movie_id"))

    if movie_id not in MOVIES_BY_ID:
        return jsonify({"error": "Invalid MovieID"}), 400

    if movie_id not in USER_SESSIONS[user_id]:
        USER_SESSIONS[user_id].append(movie_id)

    return jsonify({"status": "recorded"})


# -------------------------------------------------------
# RECOMMEND (Masked Prediction)
# -------------------------------------------------------

@app.route("/recommend", methods=["GET"])
def recommend():

    user_id = get_session_user()

    history = USER_SESSIONS.get(user_id, [])

    if MODEL is None:
        return jsonify({"error": "Model not available"}), 500

    if len(history) < MIN_SEQ_LEN:
        return trending_movies()

    history = history[-MAX_LEN:]

    idx_history = [
        CATALOG.pid_to_idx[h]
        for h in history
        if h in CATALOG.pid_to_idx
    ]

    if len(idx_history) < MIN_SEQ_LEN:
        return trending_movies()

    # Mask last item
    idx_history[-1] = MODEL.mask_token

    pids = torch.tensor([idx_history], dtype=torch.long, device=device)

    MODEL.eval()

    with torch.no_grad():
        logits = MODEL(pids)

    scores = logits[0, -1].cpu().numpy()

    ranked_idx = np.argsort(-scores)

    recs = []

    for idx in ranked_idx:

        if idx == 0 or idx == MODEL.mask_token:
            continue

        pid = CATALOG.idx_to_pid.get(idx)

        if pid is None or pid in history:
            continue

        movie = MOVIES_BY_ID.get(pid)

        if movie is None:
            continue

        recs.append({
            "MovieID": int(pid),
            "Title": movie["Title"],
            "Genres": movie["Genres"]
        })

        if len(recs) >= 20:
            break

    return jsonify(recs[:10])


# -------------------------------------------------------
# TRENDING
# -------------------------------------------------------

@app.route("/trending", methods=["GET"])
def trending_movies():

    top = (
        RATINGS_DF.groupby("MovieID")
        .size()
        .sort_values(ascending=False)
        .head(20)
        .index
    )

    movies = []

    for pid in top:

        movie = MOVIES_BY_ID.get(pid)

        if movie:
            movies.append({
                "MovieID": int(pid),
                "Title": movie["Title"],
                "Genres": movie["Genres"]
            })

    return jsonify(movies)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/toprated", methods=["GET"])
def top_rated():

    avg = (
        RATINGS_DF.groupby("MovieID")["Rating"]
        .mean()
        .sort_values(ascending=False)
        .head(20)
        .index
    )

    movies = []

    for pid in avg:

        movie = MOVIES_BY_ID.get(pid)

        if movie:
            movies.append({
                "MovieID": int(pid),
                "Title": movie["Title"],
                "Genres": movie["Genres"]
            })

    return jsonify(movies)

@app.route("/movies", methods=["GET"])
def list_movies():

    sample = MOVIES_DF.sample(20)

    movies = []

    for _, row in sample.iterrows():
        movies.append({
            "MovieID": int(row["MovieID"]),
            "Title": row["Title"],
            "Genres": row["Genres"]
        })

    return jsonify(movies)

@app.route("/history", methods=["GET"])
def get_history():

    user_id = get_session_user()

    history = USER_SESSIONS.get(user_id, [])

    movies = []

    for pid in history:
        movie = MOVIES_BY_ID.get(pid)

        if movie:
            movies.append({
                "MovieID": int(pid),
                "Title": movie["Title"],
                "Genres": movie["Genres"]
            })

    return jsonify(movies)
# -------------------------------------------------------
# MAIN
# -------------------------------------------------------

if __name__ == "__main__":

    load_movielens_data()
    load_or_train_model()

    # ===============================
    # OFFLINE EVALUATION
    # ===============================
    from evaluation import evaluate
    import random

    print("\n[INFO] Building item embeddings...")
    MODEL.eval()

    # Build user sequences from dataset
    ratings_sorted = RATINGS_DF.sort_values("Timestamp")
    user_sequences = (
        ratings_sorted.groupby("UserID")["MovieID"]
        .apply(list)
        .to_dict()
    )

    # Prepare test data
    sequences = [
        seq[-MAX_LEN:]
        for seq in user_sequences.values()
        if len(seq) >= MIN_SEQ_LEN + 1
    ]

    test_data = [
        (s[:-1], s[-1])
        for s in sequences
    ]

    print("\nStarting evaluation...")

    metrics = evaluate(
        MODEL,
        CATALOG,
        test_data,
        device,
        k=10
    )

    print("\nEvaluation Results")
    print(f"HR@10: {metrics['HR@10']:.4f}")
    print(f"NDCG@10: {metrics['NDCG@10']:.4f}")
    print(f"MRR: {metrics['MRR']:.4f}")

    # ===============================
    # START FLASK
    # =================
    # ==============
    app.run(debug=True)
