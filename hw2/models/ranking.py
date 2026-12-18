import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker


def choose_threshold(labels, scores):
    order = np.argsort(-scores, kind="stable")
    y, p = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    positive = np.cumsum(y)[ends]
    f1 = 2 * positive / (ends + 1 + y.sum())
    return float(p[ends[f1.argmax()]])


def fit_relevance(matrix, targets, parts, seed):
    train, validation = parts["train"], parts["validation"]
    model = CatBoostClassifier(
        iterations=2000,
        depth=6,
        learning_rate=0.12,
        loss_function="Logloss",
        eval_metric="F1",
        l2_leaf_reg=5,
        random_seed=seed,
        thread_count=10,
        allow_writing_files=False,
    )
    model.fit(
        matrix[train],
        targets[train],
        eval_set=(matrix[validation], targets[validation]),
        early_stopping_rounds=50,
        verbose=False,
    )
    return model


def preference_pairs(targets):
    pairs = []
    for i, left in enumerate(targets):
        for j in range(i + 1, len(targets)):
            right = targets[j]
            if left != right:
                winner, loser = (i, j) if left > right else (j, i)
                pairs.append((winner, loser, float(abs(left - right))))
    return pairs


class AttractivenessFeatures:
    def __init__(self, base, snapshot):
        self.base = base
        self.exposures = snapshot["exposures"]
        self.clicks = snapshot["clicks"]
        self.prior = self.clicks.sum() / max(1, self.exposures.sum())

    def frame(self, anchors, candidates, features=None):
        a, b = (np.asarray(anchors, dtype=int), np.asarray(candidates, dtype=int))
        if features is None:
            features = self.base.frame(a, b)
        return features.with_columns(
            pl.Series("anchor_log_users", np.log1p(self.clicks[a])),
            pl.Series("candidate_log_exposures", np.log1p(self.exposures[b])),
            pl.Series("candidate_log_clicks", np.log1p(self.clicks[b])),
            pl.Series(
                "candidate_smoothed_ctr", (self.clicks[b] + 20 * self.prior) / (self.exposures[b] + 20)
            ),
        )


def logged_groups(anchors, ratings, filtered):
    pairs = anchors.join(ratings, on="user_id")
    observed = pairs.join(
        filtered.select("anchor_index", "candidate_index", "relevance_score"),
        on=["anchor_index", "candidate_index"],
    )
    groups = observed.filter(pl.col("target").n_unique().over("user_id", "anchor_index") == 2)
    return groups.with_columns(pl.struct("user_id", "anchor_index").rank("dense").alias("group_id")).sort(
        "group_id", "candidate_index"
    )


def pool_for_groups(frame, matrix):
    from catboost import Pool

    pairs, weights = ([], [])
    offset = 0
    for _, group in frame.group_by("group_id", maintain_order=True):
        for winner, loser, weight in preference_pairs(group["target"].to_list()):
            pairs.append((offset + winner, offset + loser))
            weights.append(weight)
        offset += group.height
    return (
        Pool(
            matrix.to_numpy(),
            label=frame["target"].to_numpy(),
            group_id=frame["group_id"].to_numpy(),
            pairs=pairs,
            pairs_weight=weights,
            feature_names=matrix.columns,
        ),
        len(pairs),
    )


def group_ndcg(frame, score, k=10):
    values = []
    for _, group in frame.group_by("group_id", maintain_order=True):
        labels = group["target"].to_numpy()
        order = np.argsort(-group[score].to_numpy(), kind="stable")
        discount = 1 / np.log2(np.arange(min(k, len(labels))) + 2)
        ideal = np.sort(labels)[::-1][:k] @ discount
        values.append(labels[order][:k] @ discount / ideal)
    return float(np.mean(values))


def fit_attractiveness(train_pool, validation_pool, seed):
    model = CatBoostRanker(
        iterations=2000,
        depth=6,
        learning_rate=0.05,
        loss_function="PairLogit",
        eval_metric="NDCG:top=10",
        l2_leaf_reg=5,
        random_seed=seed,
        thread_count=10,
        allow_writing_files=False,
    )
    model.fit(train_pool, eval_set=validation_pool, early_stopping_rounds=60, verbose=False)
    return model
