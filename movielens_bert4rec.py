import hashlib
from typing import List
import torch
import torch.nn as nn

# ==========================================================
# CONSTANTS
# ==========================================================

TITLE_VOCAB_SIZE = 8192
TITLE_MAX_WORDS = 16

MIN_SEQ_LEN = 8
MAX_LEN = 50
MASK_PROB = 0.15


# ==========================================================
# UTILS
# ==========================================================

def tokenise_title(title: str) -> List[int]:
    words = str(title).lower().split()[:TITLE_MAX_WORDS]
    return [
        (int(hashlib.md5(w.encode()).hexdigest(), 16) % (TITLE_VOCAB_SIZE - 1)) + 1
        for w in words
    ]


# ==========================================================
# CATALOG
# ==========================================================

class CatalogFeatureBuilder:

    def __init__(self, movies_df, ratings_df):

        self.df = movies_df.reset_index(drop=True)

        rating_means = ratings_df.groupby("MovieID")["Rating"].mean().to_dict()

        self.rating_norm = [
            rating_means.get(mid, 0.0) / 5.0
            for mid in self.df["MovieID"]
        ]

        self.df["genre_list"] = self.df["Genres"].str.split("|")

        all_genres = sorted(
            set(g for genres in self.df["genre_list"] for g in genres)
        )

        self.genre_vocab = {g: i + 1 for i, g in enumerate(all_genres)}

        self.genre_ids = [
            self.genre_vocab.get(genres[0], 0)
            if genres else 0
            for genres in self.df["genre_list"]
        ]

        self.title_ids = []
        for t in self.df["Title"].fillna(""):
            toks = tokenise_title(t)
            padded = toks + [0] * (TITLE_MAX_WORDS - len(toks))
            self.title_ids.append(padded)

        self.pid_to_idx = {
            pid: i + 1 for i, pid in enumerate(self.df["MovieID"])
        }

        self.idx_to_pid = {
            i + 1: pid for i, pid in enumerate(self.df["MovieID"])
        }

        self.num_items = len(self.df)

    # SAFE VERSION (handles MASK & PAD)
    def get_feature_tensors(self, idxs, device):

        word_features = []
        genre_features = []
        numeric_features = []

        for i in idxs:

            if i == 0 or i > self.num_items:
                word_features.append([0] * TITLE_MAX_WORDS)
                genre_features.append(0)
                numeric_features.append([0.0])
            else:
                word_features.append(self.title_ids[i - 1])
                genre_features.append(self.genre_ids[i - 1])
                numeric_features.append([self.rating_norm[i - 1]])

        word_ids = torch.tensor(word_features, dtype=torch.long, device=device)
        genre_ids = torch.tensor(genre_features, dtype=torch.long, device=device)
        numerics = torch.tensor(numeric_features, dtype=torch.float, device=device)

        return word_ids, genre_ids, numerics


# ==========================================================
# PRODUCT ENCODER
# ==========================================================

class ProductEncoder(nn.Module):

    def __init__(self, num_genres, hidden_dim=128):
        super().__init__()

        self.word_emb = nn.Embedding(TITLE_VOCAB_SIZE, 64, padding_idx=0)
        self.genre_emb = nn.Embedding(num_genres + 1, 16, padding_idx=0)
        self.num_proj = nn.Linear(1, 16)

        self.fusion = nn.Sequential(
            nn.Linear(64 + 16 + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, word_ids, genre_ids, numerics):

        mask = (word_ids != 0).float()
        emb = self.word_emb(word_ids)

        counts = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        title = (emb * mask.unsqueeze(-1)).sum(dim=1) / counts

        g = self.genre_emb(genre_ids)
        n = self.num_proj(numerics)

        x = torch.cat([title, g, n], dim=-1)

        return self.fusion(x)


# ==========================================================
# BERT4REC MODEL
# ==========================================================

class EnhancedBERT4Rec(nn.Module):

    def __init__(self, catalog, hidden_dim=256):
        super().__init__()

        self.catalog = catalog
        self.hidden_dim = hidden_dim

        self.pad_token = 0
        self.mask_token = catalog.num_items + 1

        self.encoder = ProductEncoder(len(catalog.genre_vocab), hidden_dim)
        self.pos_emb = nn.Embedding(MAX_LEN, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4
        )

        self.layer_norm = nn.LayerNorm(hidden_dim)

        self.output_layer = nn.Linear(hidden_dim, catalog.num_items + 2)

    def forward(self, pids):

        device = pids.device
        B, T = pids.shape

        positions = torch.arange(T, device=device).unsqueeze(0).expand(B, T)

        flat_ids = pids.reshape(-1).tolist()

        word_ids, genre_ids, numerics = self.catalog.get_feature_tensors(
            flat_ids, device
        )

        prod_emb = self.encoder(word_ids, genre_ids, numerics)
        prod_emb = prod_emb.view(B, T, -1)

        prod_emb = prod_emb + self.pos_emb(positions)
        prod_emb = self.layer_norm(prod_emb)

        padding_mask = (pids == self.pad_token)

        output = self.transformer(
            prod_emb,
            src_key_padding_mask=padding_mask
        )

        logits = self.output_layer(output)

        return logits