"""Collections, download, duplicate detection and the leakage-safe split.

Four independent CC BY 4.0 collections are used. They were photographed by
different people, in different places, with different cameras, which is what
makes an honest generalisation test possible: hold one out entirely.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

#: The six diseases this project classifies, in a fixed order.
CLASSES = ["bacterial_leaf_blight", "blast", "brown_spot", "leaf_smut", "tungro", "healthy"]

#: Each entry maps that collection's own class names onto :data:`CLASSES`.
#: ``None`` means "a real class, but not one of ours" and the photo is skipped.
COLLECTIONS: dict[str, dict] = {
    "iot-ricemobilenet": {
        "repo": "Project-AgML/rice_leaf_disease_classification_bd",
        "files": ["data/train-00000-of-00001.parquet"],
        "place": "Bangladesh",
        "credit": "IoT-RiceMobileNet, Masud et al. 2026 (Zenodo, doi:10.5281/zenodo.21140529), CC BY 4.0",
        "map": {"bacterialleafblight": "bacterial_leaf_blight", "brownspot": "brown_spot",
                "healthy": "healthy", "leafblast": "blast", "leafscald": None, "narrowbrownspot": None},
    },
    "hasan-2025": {
        "repo": "Project-AgML/rice_disease_classification_bangladesh",
        "files": ["raw/train-00000-of-00002.parquet", "raw/train-00001-of-00002.parquet"],
        "place": "Bangladesh",
        "credit": "A comprehensive dataset of rice leaf images, Hasan et al. 2025 (Data in Brief 111977), CC BY 4.0",
        "map": {"healthy": "healthy", "insect": None, "leafscald": None, "rice": None,
                "riceblast": "blast", "riceleaffolder": None, "ricestripes": None, "ricetungro": "tungro"},
    },
    "uci": {
        "repo": "Project-AgML/uci_rice_leaf_diseases_classification",
        "files": ["data/train-00000-of-00001.parquet"],
        "place": "India",
        "credit": "Rice Leaf Diseases, Prajapati, Shah and Dabhi (UCI Machine Learning Repository), CC BY 4.0",
        "map": {"bacterialleafblight": "bacterial_leaf_blight", "brownspot": "brown_spot",
                "leafsmut": "leaf_smut"},
    },
    "dhan-shomadhan": {
        "repo": "Project-AgML/Dhan-Shomadhan_rice_leaf_disease_classification",
        "files": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
        "place": "Bangladesh",
        "credit": "Dhan-Shomadhan, Hossain et al. (Mendeley Data, doi:10.17632/znsxdctwtt.1), CC BY 4.0",
        "map": {"brownspot": "brown_spot", "browonspot": "brown_spot", "leafscaled": None,
                "riceblast": "blast", "ricetungro": "tungro", "riceturgro": "tungro",
                "shathblight": None, "sheathblight": None},
    },
}


def tidy(name) -> str:
    """Lowercase and strip punctuation, so "Bacterial Leaf Blight_1" matches a map key."""
    return "".join(c for c in str(name).lower() if c.isalnum())


def class_names(parquet_file) -> list[str]:
    """The class names Hugging Face stores in the parquet metadata."""
    meta = json.loads(parquet_file.schema_arrow.metadata[b"huggingface"])
    return meta["info"]["features"]["label"]["names"]


def fetch_photos(work: str | Path, max_per_class: int = 400, collections=None) -> pd.DataFrame:
    """Download up to ``max_per_class`` photos of each class from each collection.

    The parquet files are read over the network a row group at a time, so only the
    photos actually kept are transferred rather than the full 1.5 GB.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download

    collections = collections or COLLECTIONS
    photos = Path(work) / "photos"
    fs = HfFileSystem()
    rows = []

    for key, spec in collections.items():
        kept = {c: 0 for c in CLASSES}
        supplies = {v for v in spec["map"].values() if v}
        enough = lambda: all(kept[c] >= max_per_class for c in supplies)  # noqa: E731
        for name in spec["files"]:
            if enough():
                break
            try:
                handle = fs.open(f"datasets/{spec['repo']}/{name}", "rb")
            except Exception:                       # fall back to a full download
                handle = open(hf_hub_download(spec["repo"], name, repo_type="dataset"), "rb")
            with handle:
                pf = pq.ParquetFile(handle)
                names = class_names(pf)
                for group in range(pf.num_row_groups):
                    if enough():
                        break
                    for r in pf.read_row_group(group, columns=["image", "label"]).to_pylist():
                        raw = names[r["label"]] if isinstance(r["label"], int) else str(r["label"])
                        label = spec["map"].get(tidy(raw), "unmapped")
                        if label is None or label == "unmapped" or kept[label] >= max_per_class:
                            continue
                        folder = photos / key / label
                        folder.mkdir(parents=True, exist_ok=True)
                        out = folder / f"{kept[label]:05d}.jpg"
                        if not out.exists():
                            with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                                im = im.convert("RGB")
                                im.thumbnail((320, 320), Image.LANCZOS)
                                im.save(out, "JPEG", quality=92)
                        rows.append({"path": str(out), "label": label, "collection": key})
                        kept[label] += 1
    return pd.DataFrame(rows)


def fingerprint(path, size: int = 8) -> np.ndarray:
    """A difference hash: brightness compared left to right, as 64 bits in 8 bytes."""
    with Image.open(path) as im:
        grey = im.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(grey, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


def group_duplicates(paths, close_bits: int = 6) -> list[int]:
    """Group near-identical photos, so copies of one leaf never cross a split.

    Returns one group id per path. Two photos join a group when their difference
    hashes differ by at most ``close_bits`` of 64.
    """
    bits = np.unpackbits(np.stack([fingerprint(p) for p in paths]), axis=1).astype(np.int8)
    parent = list(range(len(bits)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for start in range(0, len(bits), 2000):
        block = bits[start:start + 2000]
        # matching bits = agreements on ones plus agreements on zeros
        same = block @ bits.T + (1 - block) @ (1 - bits).T
        for a, b in np.argwhere(same >= 64 - close_bits):
            if start + a != b:
                union(start + int(a), int(b))
    return [find(i) for i in range(len(bits))]


def split(frame: pd.DataFrame, held_out: str = "dhan-shomadhan", seed: int = 7):
    """Split with both leaks closed.

    One whole collection is held out as the hard test set. The rest is divided by
    duplicate group, so no leaf appears on two sides. Classes the training split
    never sees are dropped from the test sets rather than counted as certain failures.

    Returns ``(train, val, test, unseen, present)``.
    """
    from sklearn.model_selection import GroupShuffleSplit

    if held_out not in set(frame["collection"]):
        raise ValueError(f"held_out must be one of {sorted(set(frame['collection']))}")

    unseen = frame[frame["collection"] == held_out].reset_index(drop=True)
    pool = frame[frame["collection"] != held_out].reset_index(drop=True)

    train_i, rest_i = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed)
                           .split(pool, groups=pool["group"]))
    rest = pool.iloc[rest_i].reset_index(drop=True)
    val_i, test_i = next(GroupShuffleSplit(1, test_size=0.5, random_state=seed)
                         .split(rest, groups=rest["group"]))

    train = pool.iloc[train_i].reset_index(drop=True)
    val = rest.iloc[val_i].reset_index(drop=True)
    test = rest.iloc[test_i].reset_index(drop=True)

    shared = set(train["group"]) & (set(val["group"]) | set(test["group"]))
    if shared:
        raise AssertionError(f"{len(shared)} leaf groups leaked between train and test")

    present = [c for c in CLASSES if c in set(train["label"])]
    keep = lambda f: f[f["label"].isin(present)].reset_index(drop=True)  # noqa: E731
    val, test, unseen = keep(val), keep(test), keep(unseen)
    if not len(unseen):
        raise ValueError(f"nothing left to test on after holding out {held_out}")
    return train, val, test, unseen, present


def build(work: str | Path, max_per_class: int = 400, held_out: str = "dhan-shomadhan", seed: int = 7):
    """Download, fingerprint and split in one call."""
    frame = fetch_photos(work, max_per_class)
    frame["group"] = group_duplicates(frame["path"])
    return (frame, *split(frame, held_out, seed))


# --------------------------------------------------------------- torch plumbing
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def transforms(img_size: int = 160):
    """``(train, eval)`` transforms. Colour jitter is deliberately strong: it is the
    main defence against the model recognising a collection's camera and lighting."""
    from torchvision import transforms as T

    train = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.4, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation(20)], p=0.5),
        T.ColorJitter(0.4, 0.4, 0.4, 0.06),
        T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.25),
        T.RandomGrayscale(0.05),
        T.ToTensor(), T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    evaluate = T.Compose([
        T.Resize(int(img_size * 1.14)), T.CenterCrop(img_size),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])
    return train, evaluate


class Leaves:
    """Yields ``(image, disease index, healthy flag)``; the third is the auxiliary task."""

    def __init__(self, frame: pd.DataFrame, transform, classes):
        self.rows = frame.reset_index(drop=True)
        self.transform = transform
        self.classes = list(classes)
        self.index = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        with Image.open(row["path"]) as im:
            x = self.transform(im.convert("RGB"))
        y = self.index[row["label"]]
        return x, y, int(row["label"] == "healthy")


def loader(frame, transform, classes, batch=64, shuffle=False, balance=False, workers=2):
    """A DataLoader; ``balance=True`` samples rare diseases as often as common ones."""
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    data = Leaves(frame, transform, classes)
    if balance:
        counts = frame["label"].value_counts()
        weights = frame["label"].map(lambda c: 1.0 / counts[c]).to_numpy()
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                        len(weights), replacement=True)
        return DataLoader(data, batch_size=batch, sampler=sampler, num_workers=workers,
                          pin_memory=True, drop_last=True)
    return DataLoader(data, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True)


def credits(collections=None) -> str:
    """The attribution line the CC BY licences require of anything built on these photos."""
    collections = collections or COLLECTIONS
    return "\n".join(f"- {spec['credit']}" for spec in collections.values())
