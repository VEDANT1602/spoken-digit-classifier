"""Compare familiar and held-out speakers on the same official FSDD test clips."""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.exceptions import ConvergenceWarning

from data import build_xy, load_fsdd
from train import build_model


def clip_ids(split, directory):
    names, speakers = [], []
    for row in load_fsdd(split, dataset_dir=directory):
        name = Path(row["audio"]["path"]).stem
        digit, speaker, recording = name.rsplit("_", 2)
        if int(digit) != int(row["label"]) or not recording.isdigit() or not speaker:
            raise ValueError(f"Unexpected FSDD filename or label: {name}")
        names.append(name)
        speakers.append(speaker)
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate recording in {split}")
    return set(names), np.array(speakers)


def compare(directory):
    train_ids, train_speaker = clip_ids("train", directory)
    test_ids, test_speaker = clip_ids("test", directory)
    if train_ids & test_ids:
        raise ValueError("Overlapping recording IDs across official splits")
    x, y = build_xy("train", dataset_dir=directory)
    x_test, y_test = build_xy("test", dataset_dir=directory)
    if len(train_speaker) != len(x) or len(test_speaker) != len(x_test):
        raise ValueError("Feature and speaker counts disagree")

    def predict(train_indices, test_indices):
        # With more clips than features, the primal solver converges reliably here.
        pipeline = build_model().set_params(clf__dual=False, clf__max_iter=10000, clf__random_state=42)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(x[train_indices], y[train_indices])
        return pipeline.predict(x_test[test_indices])

    official = predict(np.arange(len(x)), np.arange(len(x_test)))
    by_speaker = []
    for name in sorted(set(test_speaker)):
        evaluation = np.flatnonzero(test_speaker == name)
        held_out = np.flatnonzero(train_speaker != name)
        # The comparison sees the test speaker, but fits on exactly as many clips.
        strata = [f"{s}/{digit}" for s, digit in zip(train_speaker, y)]
        split = StratifiedShuffleSplit(n_splits=1, train_size=len(held_out), random_state=42)
        size_matched, _ = next(split.split(x, strata))
        familiar = predict(size_matched, evaluation)
        unseen = predict(held_out, evaluation)
        truth = y_test[evaluation]
        by_speaker.append(dict(speaker=str(name), test_clips=len(evaluation),
                               training_clips_per_arm=len(held_out),
                               full_train_correct=int(np.sum(official[evaluation] == truth)),
                               size_matched_correct=int(np.sum(familiar == truth)),
                               held_out_correct=int(np.sum(unseen == truth)),
                               familiar_only_correct=int(np.sum((familiar == truth) & (unseen != truth))),
                               unseen_only_correct=int(np.sum((familiar != truth) & (unseen == truth)))))
    return dict(source="FSDD official train/test shards", model="standardized linear SVM, C=1, primal squared hinge",
                seed=42, train_clips=len(x),
                test_clips=len(x_test), shared_speakers=sorted(set(train_speaker) & set(test_speaker)),
                per_speaker=by_speaker,
                correct={key:sum(row[key] for row in by_speaker) for key in
                         ("full_train_correct","size_matched_correct","held_out_correct")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, help="Directory of original FSDD Parquet shards")
    parser.add_argument("--output", type=Path, default=Path("evidence/speaker-holdout.json"))
    args = parser.parse_args()
    result = compare(args.dataset_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["correct"])
