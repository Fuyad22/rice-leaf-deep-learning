#!/usr/bin/env python
"""Run the whole pipeline headless and write everything a report needs into results/.

    python scripts/run_all.py --quick          # ~10 minutes on a T4, fewer photos
    python scripts/run_all.py                  # the full comparison
    python scripts/run_all.py --held-out uci   # hold a different collection out

Every number is produced twice: on photos from collections the model trained on,
and on a collection it has never seen. The gap between them is the finding.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ricelab import data, evaluate, explain, models, train     # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--img-size", type=int, default=160)
    p.add_argument("--max-per-class", type=int, default=400)
    p.add_argument("--held-out", default="dhan-shomadhan", choices=list(data.COLLECTIONS))
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--epochs", type=int, default=12, help="for the from-scratch models")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--work", default="work", help="where photos and weights are cached")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true", help="fewer photos and epochs, for a smoke run")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    if args.quick:
        args.max_per_class, args.epochs, args.img_size = 60, 2, 128

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}  |  held out: {args.held_out}\n")

    # 1. data, with both leaks closed
    frame = data.fetch_photos(args.work, args.max_per_class)
    frame["group"] = data.group_duplicates(frame["path"])
    copies = len(frame) - frame["group"].nunique()
    train_df, val_df, test_df, unseen_df, present = data.split(frame, args.held_out, args.seed)
    print(f"{len(frame)} photos, {frame['group'].nunique()} distinct leaves ({copies} near-copies)")
    print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | "
          f"unseen {len(unseen_df)} | classes {present}\n")

    train_tf, eval_tf = data.transforms(args.img_size)
    make = lambda f, **kw: data.loader(f, eval_tf, present, args.batch,          # noqa: E731
                                       workers=args.workers, **kw)
    train_dl = data.loader(train_df, train_tf, present, args.batch, balance=True,
                           workers=args.workers)
    val_dl, test_dl, unseen_dl = make(val_df), make(test_df), make(unseen_df)
    loaders = {"same collections": test_dl, "unseen collection": unseen_dl}

    trained, history = {}, {}
    common = dict(device=device, out_dir=args.work)

    # 2. custom CNN with attention
    net = models.CustomCNN(len(present))
    history["custom CNN + CBAM"] = train.fit(net, train_dl, val_dl, args.epochs, lr=1e-3,
                                             name="custom_cnn", **common)
    trained["custom CNN + CBAM"] = net

    # 3. pretrained, frozen then fine-tuned
    for arch, short in [("resnet18", "ResNet18"), ("efficientnet_b0", "EfficientNet-B0")]:
        frozen = models.pretrained(arch, len(present), frozen=True)
        history[f"{short} (frozen)"] = train.fit(frozen, train_dl, val_dl, max(3, args.epochs // 2),
                                                 lr=2e-3, name=f"{arch}_frozen", patience=4, **common)
        trained[f"{short} (frozen)"] = frozen

        tuned = models.pretrained(arch, len(present))
        tuned.load_state_dict(frozen.state_dict())
        for q in tuned.parameters():
            q.requires_grad = True
        history[f"{short} (fine-tuned)"] = train.fit(tuned, train_dl, val_dl,
                                                     max(3, args.epochs // 2), lr=2e-4,
                                                     name=f"{arch}_finetuned", patience=4, **common)
        trained[f"{short} (fine-tuned)"] = tuned

    # 4. CNN + transformer hybrid
    hybrid = models.CNNTransformer(len(present), img_size=args.img_size)
    history["CNN + Transformer"] = train.fit(hybrid, train_dl, val_dl, args.epochs, lr=6e-4,
                                             name="cnn_transformer", **common)
    trained["CNN + Transformer"] = hybrid

    # 5. multitask: disease and healthy-or-not from one backbone
    multi = models.CustomCNN(len(present), heads=2)
    history["multitask CNN"] = train.fit(multi, train_dl, val_dl, args.epochs, lr=1e-3,
                                         name="multitask", extra_loss=train.multitask_loss(),
                                         **common)
    trained["multitask CNN"] = multi

    # 6. score them all the same way, on both test sets
    table, stored = evaluate.compare(trained, loaders, device)
    table.to_csv(out / "model_comparison.csv")
    best = table.index[0]

    with open(out / "classification_report.txt", "w", encoding="utf-8") as fh:
        for where in loaders:
            fh.write(f"--- {best}, {where} ---\n")
            fh.write(evaluate.report(*stored[(best, where)], present) + "\n")

    evaluate.comparison_figure(table, out / "model_comparison.png")
    evaluate.confusion_figure(stored, best, present, out / "confusion.png")
    explain.figure(trained[best], unseen_dl, present, data.MEAN, data.STD, device,
                   path=out / "gradcam.png")

    for name, frame_ in history.items():
        frame_.to_csv(out / f"history_{name.replace(' ', '_').replace('+', 'and')}.csv", index=False)

    summary = {
        "held_out": args.held_out, "classes": present, "img_size": args.img_size,
        "photos": len(frame), "near_duplicates": copies,
        "splits": {"train": len(train_df), "val": len(val_df),
                   "test": len(test_df), "unseen": len(unseen_df)},
        "best_on_unseen": best,
        "results": json.loads(table.to_json(orient="index")),
        "credits": data.credits(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nMODEL COMPARISON (macro F1)\n")
    same, hard = table["macro F1 (same collections)"], table["macro F1 (unseen collection)"]
    for name in table.index:
        print(f"  {name:<34} same {same[name]:.1%}   unseen {hard[name]:.1%}   "
              f"drop {same[name] - hard[name]:+.1%}")
    print(f"\n  best on the unseen collection: {best} at {hard.iloc[0]:.1%} macro F1")
    print(f"  average drop across {len(table)} models: {(same - hard).mean():.1%}")
    print(f"\nwritten to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
