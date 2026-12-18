import numpy as np
import polars as pl


def user_metrics(cohort, pools, k=100):
    rows = []
    for row in cohort.select("user_id", "positives").iter_rows(named=True):
        target = set(row["positives"])
        if not target:
            raise ValueError("Evaluation users must have a held-out positive")
        top = pools.get(row["user_id"], [])[:k]
        hits = np.array([candidate in target for candidate in top], dtype=float)
        dcg = float(np.sum(hits / np.log2(np.arange(len(top)) + 2)))
        ideal = float(np.sum(1 / np.log2(np.arange(min(k, len(target))) + 2)))
        rows.append({f"NDCG@{k}": dcg / ideal, f"Recall@{k}": hits.sum() / len(target)})
    return pl.DataFrame(rows).mean().row(0, named=True)


def evaluation_cohort(profiles, known, heldout, n_users):
    positives = heldout.filter(pl.col("target") == 1).select("user_id", "candidate_index")
    available = positives.filter(pl.col("candidate_index") >= 0)
    new = available.join(
        known.select("user_id", "candidate_index"), on=["user_id", "candidate_index"], how="anti"
    )
    with_anchors = new.join(profiles.select("user_id"), on="user_id")
    targets = with_anchors.group_by("user_id").agg(pl.col("candidate_index").sort().alias("positives"))
    cohort = profiles.join(targets, on="user_id").sort("user_id")
    steps = [positives, available, new, with_anchors]
    report = pl.DataFrame(
        {
            "Условие": ["Есть оценка 1", "В каталоге", "Нет в истории", "Есть опора"],
            "Пользователи": [s["user_id"].n_unique() for s in steps],
            "Цели": [s.height for s in steps],
        }
    ).with_columns(
        (n_users - pl.col("Пользователи")).alias("Всего исключено пользователей"),
        (positives.height - pl.col("Цели")).alias("Всего исключено целей"),
    )
    return cohort, report
