"""Decode the supplied FSDD train/test splits and extract one feature row per clip."""
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet
import soundfile as sf
from datasets import Audio, load_dataset

from features import extract_features


DATASET_REVISION = "c34455c99604d35cb8d27328c267be1478efc903"


def load_fsdd(split="train", cache_dir=None, dataset_dir=None):
    if dataset_dir is not None:
        files = sorted(str(path) for path in Path(dataset_dir).glob(f"{split}-*.parquet"))
        if not files:
            raise FileNotFoundError(f"No {split} parquet shards in {dataset_dir}")
        return parquet.read_table(files, columns=["audio", "label"]).to_pylist()
    ds = load_dataset("mteb/free-spoken-digit-dataset", split=split, cache_dir=cache_dir,
                      revision=DATASET_REVISION)
    return ds.cast_column("audio", Audio(decode=False))


def build_xy(split="train", cache_dir=None, n_mfcc=20, dataset_dir=None):
    vectors, labels = [], []
    for example in load_fsdd(split=split, cache_dir=cache_dir, dataset_dir=dataset_dir):
        audio = example["audio"]
        stream = BytesIO(audio["bytes"]) if audio["bytes"] is not None else audio["path"]
        samples, rate = sf.read(stream, dtype="float32")
        vectors.append(extract_features(samples, rate, n_mfcc=n_mfcc))
        labels.append(int(example["label"]))
    return np.stack(vectors), np.asarray(labels, dtype=np.int64)


def label_names():
    return {i: str(i) for i in range(10)}
