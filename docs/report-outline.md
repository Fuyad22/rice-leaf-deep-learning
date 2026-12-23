# Report outline

One section per task, with the figure or table that evidences it. Everything listed
here is produced by `scripts/run_all.py` into `results/`, or by the notebook inline.

| # | Section | Evidence to paste in |
|---|---|---|
| 1 | Data preparation and leakage prevention | class-by-collection table; count of near-duplicate leaves; the four split sizes |
| 2 | Image processing and augmentation | the processing strip (CLAHE, leaf mask, edges); the augmented-batch grid |
| 3 | Custom CNN with attention | architecture diagram; parameter count; `history_custom_CNN_and_CBAM.csv` |
| 4 | Autoencoder (denoising and sparse) | original / corrupted / rebuilt grid; final loss; share of latent values near zero |
| 5 | Unsupervised transfer and dimensionality reduction | PCA variance curve; the two t-SNE plots; frozen-feature classifier accuracy |
| 6 | Pretrained models and fine-tuning | frozen versus fine-tuned rows of `model_comparison.csv` |
| 7 | Hybrid models | CNN+SVM and CNN+random-forest rows; CNN+Transformer row |
| 8 | Multitask learning | disease and healthy-or-not accuracy; comparison against the single-head model |
| 9 | Evaluation and model comparison | `model_comparison.csv`, `model_comparison.png`, `confusion.png`, `classification_report.txt` |
| 10 | XAI and conclusion | `gradcam.png`, with one correct and one wrong prediction discussed |

## The argument to make

Most papers on this dataset family report accuracies in the high nineties. Those numbers
come from random splits in which near-identical photographs of the same leaf sit on both
sides, and in which train and test come from the same collection. This project measures
the same architectures honestly and reports a much lower, much more useful number.

State it plainly:

1. What a random split would have claimed (the notebook trains that model deliberately).
2. What the same architecture scores on held-out leaves from collections it trained on.
3. What it scores on a collection it has never seen.

The distance between 1 and 3 is the contribution. Back it with the two t-SNE plots: if
the unsupervised features separate collections more cleanly than diseases, the model has
been offered a shortcut, and the Grad-CAM maps show whether it took it.

## What would actually improve the model

Not another architecture. The weakest classes are the ones that come from the fewest
places, so the fix is photographs from more places: more cameras, more light, more soil.
Say so in the conclusion, with the per-class table as evidence.
