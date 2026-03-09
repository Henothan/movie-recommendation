import torch
import torch.nn as nn
import torch.optim as optim
from movielens_bert4rec import BERT4Rec
from torch.utils.data import DataLoader, Dataset
import random

# --------------------------------------------------
# Dataset with Padding Support
# --------------------------------------------------

MAX_LEN = 50
PAD_TOKEN = 0


class MovieDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def pad_sequence(self, seq):
        if len(seq) >= MAX_LEN:
            return seq[-MAX_LEN:]
        return [PAD_TOKEN] * (MAX_LEN - len(seq)) + seq

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        seq = self.pad_sequence(seq)
        return torch.tensor(seq, dtype=torch.long)


# --------------------------------------------------
# Proper BERT Masking (Do NOT mask PAD)
# --------------------------------------------------

def mask_sequence(seq, mask_token, pad_token=0, mask_prob=0.15):

    labels = seq.clone()

    probability_matrix = torch.rand(seq.shape, device=seq.device)

    mask = (probability_matrix < mask_prob) & (seq != pad_token)

    seq[mask] = mask_token
    labels[~mask] = -100  # ignore non-masked

    return seq, labels


# --------------------------------------------------
# Training Function
# --------------------------------------------------

def train(model, dataloader, optimizer, device):

    model.train()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    total_loss = 0

    for batch in dataloader:

        batch = batch.to(device)

        masked_seq, labels = mask_sequence(
            batch.clone(),
            model.mask_token,
            pad_token=0
        )

        optimizer.zero_grad()

        logits = model(masked_seq)

        loss = loss_fn(
            logits.view(-1, model.num_items + 2),
            labels.view(-1)
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Example dummy sequences
dummy_sequences = [
    [1, 5, 20, 33, 40],
    [3, 8, 12, 25, 30],
    [7, 15, 19, 22, 45]
]

num_items = 100  # replace with actual max movie index

dataset = MovieDataset(dummy_sequences)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

model = BERT4Rec(num_items=num_items).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(10):
    loss = train(model, dataloader, optimizer, device)
    print(f"Epoch {epoch+1}, Loss: {loss:.6f}")

torch.save(model.state_dict(), "bert4rec_model.pth")