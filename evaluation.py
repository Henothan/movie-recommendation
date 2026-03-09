"""
Research-style evaluation for BERT4Rec
--------------------------------------

Metrics:
HR@K
NDCG@K
MRR

Protocol:
1 Positive item
99 Negative items
Masked last-item prediction
"""

import torch
import numpy as np
import random

MAX_LEN = 50


# ---------------------------------------------------
# Metrics
# ---------------------------------------------------

def hit_rate(ranklist, target):
    return 1 if target in ranklist else 0


def ndcg(ranklist, target):
    if target in ranklist:
        idx = ranklist.index(target)
        return 1 / np.log2(idx + 2)
    return 0


def mrr(ranklist, target):
    if target in ranklist:
        idx = ranklist.index(target)
        return 1 / (idx + 1)
    return 0


# ---------------------------------------------------
# Negative Sampling
# ---------------------------------------------------

def sample_negatives(catalog, target, history, n=99):

    all_items = list(catalog.pid_to_idx.keys())
    negatives = set()

    while len(negatives) < n:
        item = random.choice(all_items)

        if item != target and item not in history:
            negatives.add(item)

    return list(negatives)


# ---------------------------------------------------
# Sequence Padding
# ---------------------------------------------------

def pad_sequence(seq, max_len):

    if len(seq) >= max_len:
        return seq[-max_len:]

    return [0] * (max_len - len(seq)) + seq


# ---------------------------------------------------
# Evaluation
# ---------------------------------------------------

def evaluate(model, catalog, test_data, device, k=10):

    model.eval()

    HR = []
    NDCG = []
    MRR = []

    mask_token = model.mask_token

    for input_seq, target in test_data:

        # ---------------------------------------------------
        # Prepare sequence
        # ---------------------------------------------------

        seq = pad_sequence(input_seq, MAX_LEN)

        # Mask last item for BERT4Rec
        seq[-1] = mask_token

        seq_tensor = torch.tensor(seq, dtype=torch.long).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(seq_tensor)

        # Get prediction scores at masked position
        scores = logits[0, -1]   # (num_items)

        # ---------------------------------------------------
        # Candidate generation (1 positive + 99 negatives)
        # ---------------------------------------------------

        negatives = sample_negatives(
            catalog,
            target,
            input_seq,
            99
        )

        candidates = negatives + [target]

        candidate_idx = [
            catalog.pid_to_idx[i]
            for i in candidates
        ]

        candidate_scores = scores[candidate_idx]

        # ---------------------------------------------------
        # Ranking
        # ---------------------------------------------------

        ranking = torch.argsort(
            candidate_scores,
            descending=True
        )

        ranking = ranking.cpu().numpy()

        ranked_items = [
            candidates[i]
            for i in ranking[:k]
        ]

        # ---------------------------------------------------
        # Metrics
        # ---------------------------------------------------

        HR.append(hit_rate(ranked_items, target))
        NDCG.append(ndcg(ranked_items, target))
        MRR.append(mrr(ranked_items, target))

    results = {
        f"HR@{k}": float(np.mean(HR)),
        f"NDCG@{k}": float(np.mean(NDCG)),
        "MRR": float(np.mean(MRR)),
    }

    return results