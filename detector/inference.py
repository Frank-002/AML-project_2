"""Operazioni comuni ad addestramento e valutazione: dispositivo, passaggio in avanti, previsioni, checkpoint."""

from __future__ import annotations

import numpy as np
import torch

from .backbone import extract
from .heads import DefectHead


def pick_device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def forward(backbone, head, images, references=None):
    """Logit della testa per un batch. Immagine e riferimento passano nel backbone in un'unica chiamata."""
    if head.needs_reference:
        if references is None:
            raise ValueError(f"La testa {head.mode} ha bisogno del riferimento")
        features = extract(backbone, torch.cat((images, references)))
        image_features = [f[:len(images)] for f in features]
        reference_features = [f[len(images):] for f in features]
        return head(image_features, reference_features)
    return head(extract(backbone, images))


@torch.no_grad()
def predict(backbone, head, loader, device, return_masks=False):
    """Probabilità di difetto per ogni immagine del loader: array float32 [N, 224, 224], nell'ordine del loader.

    Con return_masks=True restituisce anche le maschere del loader (chiave "mask"), lette nello stesso passaggio.
    """
    head.eval()
    outputs, masks = [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        references = batch["reference"].to(device, non_blocking=True) if head.needs_reference else None
        outputs.append(torch.sigmoid(forward(backbone, head, images, references))[:, 0].cpu().numpy())
        if return_masks:
            masks.append(batch["mask"][:, 0].numpy())
    probabilities = np.concatenate(outputs).astype(np.float32)
    return (probabilities, np.concatenate(masks)) if return_masks else probabilities


def save_checkpoint(path, head, config, epoch, metrics):
    torch.save({"head": head.state_dict(), "config": config, "epoch": epoch, "metrics": metrics}, path)


def load_checkpoint(path, device="cpu"):
    """Testa addestrata e configurazione con cui è stata addestrata."""
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint["config"]
    head = DefectHead(config["mode"], width=config["width"], hidden=config["hidden"], dropout=config["dropout"])
    head.load_state_dict(checkpoint["head"])
    return head.to(device).eval(), config, checkpoint
