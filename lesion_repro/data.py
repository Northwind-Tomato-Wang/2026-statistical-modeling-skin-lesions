import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


@dataclass(frozen=True)
class Sample:
    id: str
    image: str
    label: int
    group: str = ""
    text: str = ""


def clinical_prompt(row):
    raw_age = row["age_approx"].strip()
    try:
        age = float(raw_age)
    except ValueError:
        age = float("nan")
    sex = clinical_field(row["sex"], "unknown sex")
    site = clinical_field(row["anatom_site_general"], "an unknown body part")
    if 0 <= age <= 120:
        return f"A dermoscopic image of a skin lesion on a {int(age)}-year-old {sex}, located on the {site}."
    return f"A dermoscopic image of a skin lesion on a patient of an unknown age and {sex}, located on the {site}."


def clinical_field(value, default):
    value = value.strip().lower()
    return default if value in {"", "na", "n/a", "nan", "unknown"} else value


def isic_samples(root):
    labels = {"Benign": 0, "Malignant": 1}
    with (root / "train-metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        samples = [
            Sample(
                row["isic_id"],
                row["isic_id"],
                labels[row["iddx_1"]],
                row["patient_id"],
                clinical_prompt(row),
            )
            for row in rows
            if row["iddx_1"] in labels
        ]
    validate_ids(samples)
    return samples, ["Benign", "Malignant"]


def read_index(path, numeric=False):
    entries = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, value = line.split(maxsplit=1)
        key = int(key)
        if key in entries:
            raise ValueError(f"Duplicate ID {key} in {path}")
        entries[key] = int(value) if numeric else value
    return entries


def sd_samples(root):
    images = read_index(root / "images.txt")
    labels = read_index(root / "image_class_labels.txt", numeric=True)
    classes = read_index(root / "classes.txt")
    if set(images) != set(labels) or set(labels.values()) != set(classes):
        raise ValueError("SD-198 annotation files disagree about image IDs or class IDs")
    class_ids = sorted(classes)
    class_to_index = {key: i for i, key in enumerate(class_ids)}
    samples = [Sample(str(key), images[key], class_to_index[labels[key]]) for key in sorted(images)]
    if len(set(images.values())) != len(samples):
        raise ValueError("SD-198 contains repeated image paths")
    return samples, [classes[key] for key in class_ids]


def validate_ids(samples):
    if len({sample.id for sample in samples}) != len(samples):
        raise ValueError("Duplicate sample IDs")


def deduplicate_sd(root, samples):
    by_digest = {}
    for sample in samples:
        with (root / "images" / sample.image).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").digest()
        by_digest.setdefault(digest, []).append(sample)
    retained = [group[0] for group in by_digest.values() if len({s.label for s in group}) == 1]
    print(f"SD-198 SHA-256 deduplication: removed {len(samples) - len(retained)} images", flush=True)
    return retained


def sample_limit(samples, limit, seed):
    if limit is None or limit >= len(samples):
        return samples
    indices, _ = train_test_split(
        np.arange(len(samples)), train_size=limit, stratify=[s.label for s in samples], random_state=seed
    )
    return [samples[i] for i in sorted(indices)]


def split_samples(samples, protocol, seed, shots=None):
    indices = np.arange(len(samples))
    labels = np.array([sample.label for sample in samples])
    if protocol == "patient":
        groups = np.array([sample.group for sample in samples])
        if any(not group for group in groups):
            raise ValueError("Patient split requires patient_id for each sample")
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train, test = next(folds.split(indices, labels, groups))
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError("Patient leakage across split")
    elif protocol == "few-shot":
        rng = np.random.default_rng(seed)
        support = []
        for label, count in sorted(Counter(labels).items()):
            if not 0 < shots < count:
                raise ValueError(f"Class {label} has {count} images, cannot use {shots} shots")
            support.extend(rng.choice(indices[labels == label], shots, replace=False))
        train = np.array(sorted(support))
        test = np.setdiff1d(indices, train)
    else:
        train, test = train_test_split(indices, test_size=0.2, random_state=seed, stratify=labels)
    if set(labels[train]) != set(labels) or set(labels[test]) != set(labels):
        raise ValueError("Every class must be present in both partitions")
    return np.sort(train), np.sort(test)


class Images:
    def __init__(self, root, dataset):
        self.root = root
        self.dataset = dataset
        self.hdf5 = None

    def __enter__(self):
        if self.dataset == "isic" and (self.root / "train-image.hdf5").is_file():
            self.hdf5 = h5py.File(self.root / "train-image.hdf5", "r")
        return self

    def __exit__(self, *_):
        if self.hdf5 is not None:
            self.hdf5.close()

    def read(self, sample):
        if self.dataset == "isic":
            source = self.root / "train-image" / "image" / (sample.image + ".jpg")
        else:
            source = self.root / "images" / Path(sample.image)
        try:
            if self.hdf5 is not None:
                source = BytesIO(self.hdf5[sample.image][()].tobytes())
            with Image.open(source) as image:
                return image.convert("RGB")
        except (KeyError, OSError, ValueError) as error:
            raise ValueError(f"Cannot load image {sample.id} from {self.root}") from error


def aligned_records(root, samples):
    """按特征缓存的样本顺序读取合法记录，避免把一张图和另一行表格拼接。"""
    with (root / "train-metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["iddx_1"] in ("Benign", "Malignant")]
    if [r["isic_id"] for r in rows] != [s.id for s in samples]:
        raise ValueError("Image and metadata order differs")
    return rows
