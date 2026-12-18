import csv
import gzip
import html
import json
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix


def unpack(data):
    data = Path(data)
    files = {"user_ratings.gz", "item_meta.gz"}
    missing = {name for name in files if not (data / name).exists()}
    if not missing:
        return
    archive = data / "zen_dataset.tar.gz"
    if not archive.exists():
        raise FileNotFoundError("Положите zen_dataset.tar.gz в папку data, см. DATA.md")
    with tarfile.open(archive, "r|*") as source:
        for member in source:
            name = Path(member.name).name
            if name in missing and member.isfile():
                target = data / name
                tmp = target.with_suffix(".part")
                with source.extractfile(member) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp.replace(target)
                missing.remove(name)
    if missing:
        raise FileNotFoundError(f"В архиве отсутствуют файлы {missing}")


def read_rows(path):
    csv.field_size_limit(100_000_000)
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def clean_text(text):
    return " ".join(html.unescape(re.sub("<[^>]*>", " ", text or "")).split())


def load_catalog(data, max_text_length=None):
    rows = []
    for row in read_rows(data / "item_meta.gz"):
        title = clean_text(row["title"])
        content = clean_text(row["content"])[:max_text_length]
        rows.append((int(row["itemId"]), title, content))
    catalog = pl.DataFrame(rows, schema=["item_id", "title", "content"], orient="row")
    assert catalog["item_id"].n_unique() == catalog.height
    return catalog.sort("item_id")


def ratings_frame(texts, item_index):
    schema = {"user_id": pl.Int32, "candidate_index": pl.Int32, "target": pl.Int8}
    frames = []
    for start in range(0, len(texts), 500):
        rows = []
        for u, text in enumerate(texts[start : start + 500], start):
            ratings = json.loads(text.replace("'", '"'))
            rows.extend((u, item_index.get(i, -1), y) for i, y in ratings.items())
        frames.append(pl.DataFrame(rows, schema=schema, orient="row"))
    ratings = pl.concat(frames)
    assert ratings["target"].is_in([0, 1]).all()
    return ratings


def load_ratings(data, item_index):
    user_ids, train, test = [], [], []
    for row in read_rows(data / "user_ratings.gz"):
        user_ids.append(int(row["userId"]))
        train.append(row["trainRatings"])
        test.append(row["testRatings"])
    assert len(set(user_ids)) == len(user_ids)
    return ratings_frame(train, item_index), test, user_ids


def split_ratings(train, seed, fm_share=8):
    rng = np.random.default_rng(seed)
    sizes = np.bincount(train["user_id"].to_numpy())
    parts = []
    for n in sizes:
        indices = rng.permutation(n)
        part = np.zeros(n, dtype=np.int8)
        part[indices[fm_share * n // 10 :]] = 1
        part[indices[9 * n // 10 :]] = 2
        parts.append(part)
    split = pl.Series("split", np.concatenate(parts))
    return [train.filter(split == i) for i in range(3)]


def frozen_feedback(history, n_users, n_items):
    likes = history.filter(pl.col("target") == 1)
    users, items = likes["user_id"].to_numpy(), likes["candidate_index"].to_numpy()
    matrix = csr_matrix((np.ones(len(items), dtype=np.float32), (users, items)), shape=(n_users, n_items))
    return dict(
        user_item=matrix,
        clicks=np.bincount(items, minlength=n_items),
        exposures=np.bincount(history["candidate_index"].to_numpy(), minlength=n_items),
    )
