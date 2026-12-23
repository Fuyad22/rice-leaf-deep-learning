# Rice leaf disease — deep learning coursework

Six rice leaf diseases, four independent photo collections, ten tasks, and one idea
running through all of them: **a model tested on photos from the collection it trained on
will flatter you.** Every number here is reported twice — on held-out photos from
collections the model saw, and on a whole collection it never saw. The gap between them
is the result worth writing up.

Classes: `bacterial_leaf_blight`, `blast`, `brown_spot`, `leaf_smut`, `tungro`, `healthy`.

## The ten tasks and where they live

| # | Task | Notebook | Package |
|---|---|---|---|
| 1 | Data preparation + leakage prevention | §1 | `ricelab.data` — `fetch_photos`, `group_duplicates`, `split` |
| 2 | Image processing + augmentation | §2 | `ricelab.data.transforms`, `Leaves`, `loader` |
| 3 | Custom CNN + attention + optimizer, loss, callbacks | §3 | `ricelab.models.CustomCNN`, `CBAM`; `ricelab.train.fit`, `EarlyStopping` |
| 4 | Autoencoder (denoising and sparse) | §4 | `ricelab.models.ConvAutoencoder`, `corrupt` |
| 5 | Unsupervised transfer + dimensionality reduction | §5 | notebook (PCA, t-SNE, frozen-feature classifiers) |
| 6 | Pretrained models + transfer learning + fine-tuning | §6 | `ricelab.models.pretrained` |
| 7 | Hybrid models | §7 | `ricelab.models.CNNTransformer`; CNN features + SVM / random forest |
| 8 | Multitask learning | §8 | `CustomCNN(heads=2)`, `ricelab.train.multitask_loss` |
| 9 | Evaluation + model comparison | §9 | `ricelab.evaluate` — `compare`, `score`, `confusion_figure` |
| 10 | XAI (Grad-CAM) + conclusion | §10 | `ricelab.explain` — `GradCAM`, `figure` |
| — | Detection (YOLOv12 / YOLO11 / RF-DETR) | appendix | `detection/README.md` |

## Run it

**In Colab**, which needs nothing installed: upload `notebooks/rice_leaf_deep_learning.ipynb`,
choose *Runtime → Change runtime type → T4 GPU*, then *Run all*. 40–70 minutes.

**Locally or on any GPU box**, headless:

```bash
pip install -r requirements.txt
python scripts/run_all.py --quick      # ~10 minutes, smaller photos, proves the pipeline
python scripts/run_all.py              # the full comparison
```

Results land in `results/`: `model_comparison.csv`, `summary.json`,
`classification_report.txt`, and the figures `model_comparison.png`, `confusion.png`,
`gradcam.png`. Photos and weights are cached in `work/` and are not committed.

**Check it without downloading anything**: `pip install pytest && pytest` runs the
pipeline on synthetic photos in a few seconds, including the two leakage guarantees.

Useful switches: `--held-out uci` to hold a different collection out, `--img-size 224`
for a slower and better run, `--max-per-class` to change how much is downloaded.

## How leakage is prevented

1. **The same leaf, photographed twice.** These collections contain many near-identical
   shots. Every photo is fingerprinted with a difference hash; photos within 6 bits of 64
   are joined into one group, and a group never crosses a split.
2. **The same collection on both sides.** A model can score well by recognising a
   collection's camera, background and lighting instead of the disease. One whole
   collection is therefore held out, and a class the training split never sees is dropped
   from the test sets rather than counted as a guaranteed failure.

The notebook also trains one model on a deliberately careless random split, so the report
can state what that split *would* have claimed next to what the honest split measures.

## The data

Downloaded at run time from Hugging Face; nothing is redistributed in this repository.
The parquet files are read a row group at a time, so only the photos actually used are
transferred. All four collections are **CC BY 4.0**, and attribution is a licence
obligation, not a courtesy:

- IoT-RiceMobileNet, Masud et al. 2026 (Zenodo, doi:10.5281/zenodo.21140529), CC BY 4.0
- A comprehensive dataset of rice leaf images, Hasan et al. 2025 (Data in Brief 111977), CC BY 4.0
- Rice Leaf Diseases, Prajapati, Shah and Dabhi (UCI Machine Learning Repository), CC BY 4.0
- Dhan-Shomadhan, Hossain et al. (Mendeley Data, doi:10.17632/znsxdctwtt.1), CC BY 4.0

No single collection has all six diseases. The default held-out collection is
`dhan-shomadhan`, and every class it contains is still taught by one of the other three,
so the unseen test is a fair one.

## Layout

```
.
├── notebooks/rice_leaf_deep_learning.ipynb   all ten tasks, self-contained, for Colab
├── src/ricelab/
│   ├── data.py        collections, download, duplicate grouping, splits, loaders
│   ├── models.py      CBAM, custom CNN, autoencoder, CNN+Transformer, timm backbones
│   ├── train.py       the training loop, early stopping, checkpointing, multitask loss
│   ├── evaluate.py    metrics, model comparison, confusion matrices
│   └── explain.py     Grad-CAM
├── scripts/run_all.py  the whole pipeline headless, writes results/
├── tests/test_pipeline.py   synthetic-photo tests, no download, no GPU
├── detection/          YOLOv12 / YOLO11 / RF-DETR: layout, licences, commands
└── docs/report-outline.md   which figure evidences which section
```

The notebook is self-contained by design, so it runs in Colab with no install step; the
package is the same code, importable and scriptable.

## Licence

Code: MIT, see `LICENSE`. Photographs: CC BY 4.0, credited above and in
`src/ricelab/data.py`. Ultralytics YOLO, used only in the detection appendix, is AGPL-3.0
— see `detection/README.md` before shipping anything built on it.
