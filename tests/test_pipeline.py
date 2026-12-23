"""Tests the pipeline on synthetic photos: no download, no GPU, a few seconds.

    pip install pytest && pytest

The leakage tests are the important ones. If `test_split_closes_both_leaks` ever
fails, every accuracy in the report is meaningless.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib                                              # noqa: E402
matplotlib.use("Agg")

from ricelab import data, evaluate, explain, models, train     # noqa: E402

LAYOUT = {
    "iot-ricemobilenet": ["bacterial_leaf_blight", "blast", "brown_spot", "healthy"],
    "hasan-2025": ["blast", "tungro", "healthy"],
    "uci": ["bacterial_leaf_blight", "brown_spot", "leaf_smut"],
    "dhan-shomadhan": ["blast", "brown_spot", "tungro"],
}


@pytest.fixture(scope="session")
def frame(tmp_path_factory) -> pd.DataFrame:
    """Four collections of noise, each with its own colour cast, plus deliberate
    near-duplicate pairs for the duplicate grouping to find."""
    root = tmp_path_factory.mktemp("photos")
    rng = np.random.default_rng(0)
    rows = []
    for tint, (collection, labels) in enumerate(LAYOUT.items()):
        for label in labels:
            folder = root / collection / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(10):
                pixels = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
                pixels[:, :, tint % 3] = np.clip(pixels[:, :, tint % 3].astype(int) + 40, 0, 255)
                path = folder / f"{i:03d}.jpg"
                Image.fromarray(pixels).save(path)
                rows.append({"path": str(path), "label": label, "collection": collection})
                if i % 5 == 0:
                    copy = folder / f"{i:03d}_copy.jpg"
                    Image.fromarray(pixels).save(copy)
                    rows.append({"path": str(copy), "label": label, "collection": collection})
    out = pd.DataFrame(rows)
    out["group"] = data.group_duplicates(out["path"])
    return out


@pytest.fixture(scope="session")
def parts(frame):
    return data.split(frame, "dhan-shomadhan", seed=7)


@pytest.fixture(scope="session")
def loaders(parts):
    train_df, val_df, test_df, unseen_df, present = parts
    train_tf, eval_tf = data.transforms(64)
    make = lambda f: data.loader(f, eval_tf, present, batch=8, workers=0)      # noqa: E731
    return {
        "train": data.loader(train_df, train_tf, present, batch=8, balance=True, workers=0),
        "val": make(val_df), "test": make(test_df), "unseen": make(unseen_df),
    }


# ----------------------------------------------------------------- leakage
def test_duplicate_grouping_finds_the_copies(frame):
    copies = len(frame) - frame["group"].nunique()
    assert copies >= 20, f"only {copies} near-copies found"


def test_split_closes_both_leaks(parts):
    train_df, val_df, test_df, unseen_df, _ = parts
    shared = set(train_df["group"]) & (set(val_df["group"]) | set(test_df["group"]))
    assert not shared, f"{len(shared)} leaf groups on both sides of the split"
    assert set(unseen_df["collection"]) == {"dhan-shomadhan"}
    assert "dhan-shomadhan" not in set(train_df["collection"])


def test_every_class_is_trainable_and_testable(parts):
    train_df, _, _, unseen_df, present = parts
    assert set(present) == set(data.CLASSES), f"missing from training: {set(data.CLASSES) - set(present)}"
    assert set(unseen_df["label"]) <= set(present), "a class the model cannot predict reached the test set"


def test_split_rejects_an_unknown_collection(frame):
    with pytest.raises(ValueError):
        data.split(frame, "not-a-collection")


# -------------------------------------------------------------------- data
def test_loader_shapes_and_healthy_flag(parts, loaders):
    x, y, healthy = next(iter(loaders["train"]))
    assert x.shape[1:] == (3, 64, 64)
    assert set(np.unique(healthy.numpy())) <= {0, 1}

    _, eval_tf = data.transforms(64)
    present = parts[4]
    dataset = data.Leaves(parts[0], eval_tf, present)
    for i in range(len(dataset)):
        _, label, flag = dataset[i]
        assert flag == int(present[label] == "healthy")


def test_attribution_covers_every_collection():
    text = data.credits()
    assert text.count("CC BY 4.0") == len(data.COLLECTIONS)
    for author in ["Masud", "Hasan", "Prajapati", "Hossain"]:
        assert author in text


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("build, shape", [
    (lambda: models.CustomCNN(6), (2, 6)),
    (lambda: models.CNNTransformer(6, img_size=64), (2, 6)),
])
def test_single_output_models(build, shape):
    assert build()(torch.randn(2, 3, 64, 64)).shape == shape


def test_two_headed_model():
    disease, healthy = models.CustomCNN(6, heads=2)(torch.randn(2, 3, 64, 64))
    assert disease.shape == (2, 6) and healthy.shape == (2, 2)


def test_autoencoder_round_trip():
    x = torch.randn(2, 3, 64, 64)
    rebuilt, latent = models.ConvAutoencoder()(models.corrupt(x))
    assert rebuilt.shape == x.shape and latent.shape == (2, 128)


def test_corrupt_actually_corrupts():
    x = torch.randn(4, 3, 64, 64)
    assert not torch.allclose(models.corrupt(x), x)


# ---------------------------------------------------------------- training
def test_fit_trains_and_checkpoints(parts, loaders, tmp_path):
    net = models.CustomCNN(len(parts[4]))
    history = train.fit(net, loaders["train"], loaders["val"], epochs=2, name="t",
                        device="cpu", out_dir=tmp_path, quiet=True)
    assert len(history) == 2
    assert history["val_acc"].between(0, 1).all()
    assert (tmp_path / "t.pt").exists()


def test_fit_with_the_multitask_loss(parts, loaders, tmp_path):
    model = models.CustomCNN(len(parts[4]), heads=2)
    history = train.fit(model, loaders["train"], loaders["val"], epochs=1, name="m",
                        device="cpu", out_dir=tmp_path, extra_loss=train.multitask_loss(),
                        quiet=True)
    assert len(history) == 1


def test_early_stopping_counts_patience():
    stopper = train.EarlyStopping(patience=2)
    assert stopper.step(0.5) == "improved"
    assert stopper.step(0.4) == "wait"
    assert stopper.step(0.3) == "stop"


# -------------------------------------------------------------- evaluation
def test_score_arithmetic():
    probs = np.array([[.7, .2, .1], [.1, .8, .1], [.3, .3, .4], [.5, .4, .1]])
    truth = np.array([0, 1, 1, 2])
    result = evaluate.score(probs, truth)
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["top-3 accuracy"] == pytest.approx(1.0)


def test_compare_scores_both_test_sets(parts, loaders, tmp_path):
    present = parts[4]
    net = models.CustomCNN(len(present))
    table, stored = evaluate.compare(
        {"custom CNN": net},
        {"same collections": loaders["test"], "unseen collection": loaders["unseen"]},
        device="cpu")
    for column in ["accuracy (same collections)", "macro F1 (unseen collection)",
                   "top-3 accuracy (unseen collection)"]:
        assert column in table.columns
    assert table["accuracy (same collections)"].between(0, 1).all()
    assert "macro avg" in evaluate.report(*stored[("custom CNN", "unseen collection")], present)

    evaluate.comparison_figure(table, tmp_path / "cmp.png")
    evaluate.confusion_figure(stored, "custom CNN", present, tmp_path / "cm.png")
    assert (tmp_path / "cmp.png").stat().st_size > 8000
    assert (tmp_path / "cm.png").stat().st_size > 8000


# ------------------------------------------------------------- explanation
def test_gradcam_skips_attention_maps(parts):
    net = models.CustomCNN(len(parts[4]))
    layer = explain.last_conv(net)
    assert isinstance(layer, nn.Conv2d) and layer.out_channels >= 16


def test_gradcam_heat_is_normalised(parts):
    net = models.CustomCNN(len(parts[4]))
    heat, predicted, probs = explain.GradCAM(net, explain.last_conv(net))(torch.randn(3, 3, 64, 64))
    assert heat.shape == (3, 64, 64)
    assert heat.min() >= 0 and heat.max() <= 1 + 1e-4
    assert probs.shape == (3, len(parts[4]))


def test_gradcam_figure_renders(parts, loaders, tmp_path):
    net = models.CustomCNN(len(parts[4]))
    explain.figure(net, loaders["unseen"], parts[4], data.MEAN, data.STD, "cpu",
                   path=tmp_path / "cam.png")
    assert (tmp_path / "cam.png").stat().st_size > 8000
