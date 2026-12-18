import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import torch
from scipy.sparse import csr_matrix


def normalize_rows(vectors):
    values = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(lengths, 1e-12)


@torch.no_grad()
def neighbors(vectors, k, device, block_size=1024):
    ids = np.flatnonzero(np.linalg.norm(vectors, axis=1) > 0).astype(np.int32)
    values = torch.from_numpy(vectors[ids]).to(device)
    blocks = []
    for start in range(0, len(ids), block_size):
        block = values[start : start + block_size]
        scores = block @ values.T
        scores[:, start : start + len(block)].fill_diagonal_(-torch.inf)
        blocks.append(scores.topk(k).indices.cpu().numpy())
    candidates = ids[np.vstack(blocks)]
    weights = 1 / (60 + np.arange(1, k + 1, dtype=np.float32))
    shape = (len(vectors), len(vectors))
    return csr_matrix((np.tile(weights, len(ids)), (np.repeat(ids, k), candidates.ravel())), shape=shape)


def union_candidates(fm, lexical):
    union = (fm + lexical).tocoo()
    return pl.DataFrame({"anchor_index": union.row, "candidate_index": union.col, "source_rrf": union.data})


def pair_cosine(matrix, anchors, candidates, batch_size=4096):
    scores = np.empty(len(anchors), dtype=np.float32)

    def cosine_block(start):
        rows = slice(start, start + batch_size)
        a, b = anchors[rows], candidates[rows]
        scores[rows] = np.asarray(matrix[a].multiply(matrix[b]).sum(axis=1)).ravel()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(cosine_block, range(0, len(anchors), batch_size)))
    return scores


def split_pairs(anchors, candidates, n_items, seed):
    items = np.random.default_rng(seed).permutation(n_items)
    train, valid, check = np.split(items, [int(n_items * 0.8), int(n_items * 0.9)])
    return {
        "train": np.flatnonzero(np.isin(anchors, train) & np.isin(candidates, train)),
        "validation": np.flatnonzero(np.isin(anchors, valid) & ~np.isin(candidates, check)),
        "check": np.flatnonzero(np.isin(anchors, check)),
    }


class PairFeatures:
    def __init__(self, catalog, vectors, user_item):
        self.vectors = vectors
        self.item_user = user_item.T.tocsr()
        self.frequency = np.asarray(user_item.sum(axis=0)).ravel()
        self.title_tokens = [set(re.findall(r"\w+", s.casefold())) for s in catalog["title"]]
        self.title_lengths = np.array([len(tokens) for tokens in self.title_tokens])
        self.abstract_lengths = np.array([len(s.split()) for s in catalog["content"]])
        self.popularity = np.log1p(self.frequency)

    def frame(self, anchors, candidates):
        anchors, candidates = np.asarray(anchors), np.asarray(candidates)
        chunks = []
        for offset in range(0, len(anchors), 16384):
            a, b = anchors[offset : offset + 16384], candidates[offset : offset + 16384]
            features = {name: np.einsum("ij,ij->i", v[a], v[b]) for name, v in self.vectors.items()}
            overlap = np.asarray(self.item_user[a].multiply(self.item_user[b]).sum(axis=1)).ravel()
            denominator = np.sqrt(self.frequency[a] * self.frequency[b])
            collaborative = np.divide(
                overlap, denominator, out=np.zeros_like(overlap), where=denominator > 0
            )
            collaborative *= overlap / (overlap + 10)
            collaborative[overlap < 2] = 0
            title_jaccard = []
            for i, j in zip(a, b):
                left, right = self.title_tokens[i], self.title_tokens[j]
                common = len(left & right)
                title_jaccard.append(common / max(1, len(left) + len(right) - common))
            features.update(
                collaborative_similarity=collaborative,
                log_shared_users=np.log1p(overlap),
                title_jaccard=title_jaccard,
                min_title_words=np.minimum(self.title_lengths[a], self.title_lengths[b]),
                max_title_words=np.maximum(self.title_lengths[a], self.title_lengths[b]),
                min_abstract_words=np.minimum(self.abstract_lengths[a], self.abstract_lengths[b]),
                max_abstract_words=np.maximum(self.abstract_lengths[a], self.abstract_lengths[b]),
                min_log_popularity=np.minimum(self.popularity[a], self.popularity[b]),
                max_log_popularity=np.maximum(self.popularity[a], self.popularity[b]),
            )
            chunks.append(pl.DataFrame(features).cast(pl.Float32))
        return pl.concat(chunks)
