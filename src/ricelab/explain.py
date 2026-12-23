"""Grad-CAM: where the evidence for a prediction came from."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Weights the last convolutional feature maps by how strongly each pushed the
    predicted class, giving a heat map over the photo."""

    def __init__(self, model, layer):
        self.model = model.eval()
        self.activations = self.gradients = None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "activations", o.detach()))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def __call__(self, x, want=None):
        """Returns ``(heat maps, predicted class, probabilities)``, heat maps in 0..1."""
        out = self.model(x)
        out = out[0] if isinstance(out, tuple) else out
        want = out.argmax(1) if want is None else want
        self.model.zero_grad(set_to_none=True)
        out.gather(1, want[:, None]).sum().backward()

        weights = self.gradients.mean((2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        flat = cam.flatten(1)
        cam = (flat - flat.min(1, keepdim=True).values) / (flat.max(1, keepdim=True).values + 1e-6)
        return (cam.view(len(x), *x.shape[-2:]).cpu().numpy(),
                want.cpu().numpy(),
                out.softmax(1).detach().cpu().numpy())


def last_conv(model) -> nn.Conv2d:
    """The last real convolution. Not simply the last ``Conv2d``: inside a CBAM block
    that is a one-channel attention map, which makes a useless heat map."""
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d) and m.out_channels >= 16]
    if not convs:
        raise ValueError("no convolution wide enough to explain")
    return convs[-1]


def figure(model, dataloader, classes, mean, std, device="cuda", limit=8, path=None):
    """A grid of photos with their heat maps, correct predictions first then mistakes.
    The mistakes are the useful ones: heat on soil or a thumb means the model is
    reading the collection, not the disease."""
    import matplotlib.pyplot as plt

    cam = GradCAM(model, last_conv(model))
    x, y, _ = next(iter(dataloader))
    x, y = x[:limit * 2].to(device), y[:limit * 2].numpy()
    heat, pred, probs = cam(x)

    pictures = (x.cpu().permute(0, 2, 3, 1).numpy() * np.array(std) + np.array(mean)).clip(0, 1)
    right = [i for i in range(len(y)) if pred[i] == y[i]][: limit // 2]
    wrong = [i for i in range(len(y)) if pred[i] != y[i]][: limit // 2]
    chosen = right + wrong or list(range(min(limit, len(y))))

    fig, axes = plt.subplots(2, len(chosen), figsize=(3 * len(chosen), 6.2), squeeze=False)
    for col, i in enumerate(chosen):
        axes[0][col].imshow(pictures[i])
        axes[0][col].axis("off")
        axes[0][col].set_title(f"true {classes[y[i]]}", fontsize=9)
        axes[1][col].imshow(pictures[i])
        axes[1][col].imshow(heat[i], cmap="jet", alpha=0.45)
        axes[1][col].axis("off")
        correct = pred[i] == y[i]
        axes[1][col].set_title(f"{'correct' if correct else 'WRONG'}: {classes[pred[i]]} "
                               f"({probs[i].max():.0%})", fontsize=9,
                               color="green" if correct else "crimson")
    fig.suptitle("Grad-CAM")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig
