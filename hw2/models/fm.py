import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def item_features(title_words, n_words=4):
    n_items = title_words.shape[0]
    indices = np.zeros((n_items, n_words + 1), dtype=np.int32)
    weights = np.zeros_like(indices, dtype=np.float32)
    indices[:, 0] = np.arange(n_items)
    weights[:, 0] = 1
    for i in range(n_items):
        left, right = title_words.indptr[i : i + 2]
        order = np.argsort(-title_words.data[left:right])[:n_words] + left
        indices[i, 1 : len(order) + 1] = n_items + title_words.indices[order]
        weights[i, 1 : len(order) + 1] = title_words.data[order]
    return indices, weights


def rated_pairs(ratings, n_users):
    users = ratings["user_id"].to_numpy()
    items = ratings["candidate_index"].to_numpy()
    liked = ratings["target"].to_numpy() == 1
    negatives = items[~liked]
    counts = np.bincount(users[~liked], minlength=n_users)
    starts = np.cumsum(counts) - counts
    mask = liked & (counts[users] > 0)
    return users[mask], items[mask], negatives, starts, counts


def sample_negatives(pairs, rng):
    users, positives, negatives, starts, counts = pairs
    offsets = rng.integers(counts[users])
    return np.column_stack([users, positives, negatives[starts[users] + offsets]])


class FactorizationMachine(nn.Module):
    def __init__(self, n_users, title_words, n_factors=16, n_words=4):
        super().__init__()
        indices, weights = item_features(title_words, n_words)
        self.register_buffer("indices", torch.from_numpy(indices))
        self.register_buffer("weights", torch.from_numpy(weights))
        self.users = nn.Embedding(n_users, n_factors)
        self.features = nn.Embedding(sum(title_words.shape), n_factors + 1)
        nn.init.normal_(self.users.weight, std=0.05)
        nn.init.normal_(self.features.weight, std=0.05)
        nn.init.zeros_(self.features.weight[:, 0])

    def item_vectors(self, items):
        terms = self.features(self.indices[items]) * self.weights[items].unsqueeze(-1)
        vectors = terms[:, :, 1:]
        factors = vectors.sum(dim=1)
        interactions = (factors.square().sum(dim=1) - vectors.square().sum(dim=(1, 2))) / 2
        bias = terms[:, :, 0].sum(dim=1) + interactions
        return factors, bias

    def forward(self, users, items):
        factors, bias = self.item_vectors(items)
        return (self.users(users) * factors).sum(dim=1) + bias

    def bpr_loss(self, batch):
        users, positive, negative = batch.unbind(dim=1)
        delta = self(users, positive) - self(users, negative)
        return F.softplus(-delta).mean()

    def fit(self, history, validation, epochs=50, batch_size=32768, lr=0.01, reg=1e-6, patience=3, seed=42):
        rng = np.random.default_rng(seed)
        device = self.indices.device
        train = rated_pairs(history, self.users.num_embeddings)
        valid = rated_pairs(validation, self.users.num_embeddings)
        check = torch.from_numpy(sample_negatives(valid, rng)).to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=reg)
        best_loss = np.inf
        self.history_ = []
        for epoch in range(1, epochs + 1):
            triples = sample_negatives(train, rng)
            order = rng.permutation(len(triples))
            batches = torch.from_numpy(triples[order]).to(device)
            total = torch.zeros((), device=device)
            for batch in batches.split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = self.bpr_loss(batch)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(batch)
            with torch.no_grad():
                val_loss = self.bpr_loss(check).item()
            self.history_.append((epoch, total.item() / len(batches), val_loss))
            if val_loss < best_loss:
                self.best_epoch_ = epoch
                best_loss = val_loss
                best_weights = {k: v.detach().clone() for k, v in self.named_parameters()}
            elif epoch - self.best_epoch_ >= patience:
                break
        with torch.no_grad():
            for name, param in self.named_parameters():
                param.copy_(best_weights[name])
        return self
