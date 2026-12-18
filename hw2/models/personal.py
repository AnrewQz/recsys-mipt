import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix


def profiles(known, history_size, seed):
    positives = known.filter(pl.col("target") == 1).sort("user_id", "candidate_index")
    anchors = (
        positives.sample(fraction=1, shuffle=True, seed=seed)
        .group_by("user_id")
        .agg(pl.col("candidate_index").head(history_size).sort().alias("anchors"))
    )
    seen = known.group_by("user_id").agg(pl.col("candidate_index").sort().alias("seen"))
    return anchors.join(seen, on="user_id").sort("user_id")


def as_matrix(frame, column, shape):
    return csr_matrix(
        (np.ones(frame.height, dtype=np.float32), (frame["user_id"].to_numpy(), frame[column].to_numpy())),
        shape=shape,
    )


def list_matrix(lists, score, n_items):
    ordered = lists.select("anchor_index", "candidate_index", score).sort(
        ["anchor_index", score, "candidate_index"], descending=[False, True, False]
    )
    ranks = ordered["anchor_index"].rle().struct.field("len").to_numpy().astype(np.int64)
    start = np.repeat(np.cumsum(ranks) - ranks, ranks)
    weights = (1 / (61 + np.arange(ordered.height) - start)).astype(np.float32)
    return csr_matrix(
        (weights, (ordered["anchor_index"].to_numpy(), ordered["candidate_index"].to_numpy())),
        shape=(n_items, n_items),
    )


def user_matrices(profiles, known, shape):
    anchors = profiles.select("user_id", "anchors").explode("anchors", empty_as_null=False)
    return as_matrix(anchors, "anchors", shape), as_matrix(known, "candidate_index", shape)


def fuse_user_lists(users, matrices, lists, k):
    anchors, seen = matrices
    pools = {}
    for start in range(0, len(users), 1024):
        ids = users[start : start + 1024]
        scores = anchors[ids] @ lists
        scores = scores - scores.multiply(seen[ids])
        for row, u in enumerate(ids):
            left, right = scores.indptr[row : row + 2]
            items = scores.indices[left:right]
            order = np.lexsort((items, -scores.data[left:right]))
            pools[int(u)] = items[order[:k]].tolist()
    return pools


def popularity_lists(cohort, counts, k):
    order = np.argsort(-counts, kind="stable").tolist()
    result = {}
    for row in cohort.iter_rows(named=True):
        seen = set(row["seen"])
        result[row["user_id"]] = [i for i in order[: k + len(seen)] if i not in seen][:k]
    return result


def personal_features(pools, matrices, rel, attr, snapshot, vectors):
    anchors, _ = matrices
    rows = []
    ids = list(pools)
    for start in range(0, len(ids), 1024):
        users = ids[start : start + 1024]
        history = anchors[users]
        u = np.repeat(np.arange(len(users)), [len(pools[i]) for i in users])
        items = np.array([j for i in users for j in pools[i]], dtype=np.int32)
        if not len(items):
            continue
        data = {"user_id": np.asarray(users, dtype=np.int32)[u], "candidate_index": items}
        for name, lists in [("rel_rrf", rel), ("attr_rrf", attr)]:
            data[name] = np.asarray((history @ lists)[u, items]).ravel()
        counts = np.diff(history.indptr)
        for name, matrix in vectors.items():
            mean = history @ matrix / counts[:, None]
            data[name + "_mean"] = np.einsum("ij,ij->i", mean[u], matrix[items])
        clicks, exposures = snapshot["clicks"], snapshot["exposures"]
        prior = clicks.sum() / exposures.sum()
        data["likes"] = clicks[items]
        data["ratings"] = exposures[items]
        data["like_rate"] = (clicks[items] + 20 * prior) / (exposures[items] + 20)
        rows.append(pl.DataFrame(data))
    return pl.concat(rows)


def fit_personal(frame, ratings, stop_ids, seed):
    likes = ratings.filter(pl.col("target") == 1)
    data = frame.join(likes, on=["user_id", "candidate_index"], how="left", maintain_order="left")
    features = data.drop("user_id", "candidate_index", "target").to_numpy()
    labels = data["target"].fill_null(0).to_numpy()
    stop = np.isin(data["user_id"].to_numpy(), stop_ids)
    model = CatBoostClassifier(
        iterations=2000,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=10,
        allow_writing_files=False,
    )
    model.fit(
        features[~stop],
        labels[~stop],
        eval_set=(features[stop], labels[stop]),
        early_stopping_rounds=60,
        verbose=False,
    )
    return model


def top_lists(frame, scores, k):
    ranked = frame.with_columns(pl.Series("score", scores)).sort(
        ["user_id", "score", "candidate_index"], descending=[False, True, False]
    )
    return dict(ranked.group_by("user_id").agg(pl.col("candidate_index").head(k)).iter_rows())
