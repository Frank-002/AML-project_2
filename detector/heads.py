"""Teste leggere sopra EfficientNet-B4 congelata: predicono la maschera del difetto pixel per pixel.

Le varianti differiscono solo in ciò che ricevono, come chiede la consegna; il decoder è identico.

- single: le feature dell'immagine ispezionata F(I). Deve riconoscere il difetto dal solo aspetto,
  come un normale detector supervisionato.
- two:    per ogni livello F(I), F(R) e |F(I) - F(R)|, dove R è il rendering senza difetti alla stessa posa.
  Impara quali differenze fra immagine e riferimento sono difetti: sostituisce la regola fissa di SplatPose,
  che somma le differenze al quadrato delle stesse feature (più quella dei pixel) e le considera tutte difetti.
- diff:   solo |F(I) - F(R)|. Non è richiesta dalla consegna: è la variante più vicina a SplatPose e serve
  a capire quanto conta, per la two-stream, vedere anche le due immagini e non solo la loro differenza.

Architettura (una piccola rete fully convolutional, lezione 8 del corso):
    per ogni livello: conv 1x1 -> `width` canali, BN, ReLU, ricampionamento bilineare a 56x56 (stride 4)
    concatenazione dei 4 livelli -> conv 3x3 (hidden) -> conv 3x3 (hidden/2) -> conv 1x1 -> 1 logit
    ricampionamento bilineare a 224x224, la risoluzione delle mappe e delle maschere di SplatPose
Con i valori predefiniti la testa ha circa 0,4 milioni di parametri (387 mila la single, 422 mila la two),
contro i circa 19 milioni di EfficientNet-B4.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import CHANNELS, INPUT_SIZE

MODES = ("single", "two", "diff")


def _conv_bn_relu(cin, cout, kernel):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DefectHead(nn.Module):
    """Testa di segmentazione dei difetti; `mode` sceglie l'ingresso (vedi la docstring del modulo)."""

    def __init__(self, mode="two", channels=CHANNELS, width=64, hidden=128, fuse_size=56, out_size=INPUT_SIZE,
                 dropout=0.1):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode deve essere uno fra {MODES}, non {mode!r}")
        self.mode = mode
        self.fuse_size = fuse_size
        self.out_size = out_size
        factor = {"single": 1, "two": 3, "diff": 1}[mode]
        self.reduce = nn.ModuleList(_conv_bn_relu(factor * c, width, 1) for c in channels)
        self.decoder = nn.Sequential(
            _conv_bn_relu(width * len(channels), hidden, 3),
            nn.Dropout2d(dropout),
            _conv_bn_relu(hidden, hidden // 2, 3),
            nn.Conv2d(hidden // 2, 1, 1),
        )

    @property
    def needs_reference(self):
        return self.mode != "single"

    def combine(self, image_features, reference_features):
        """Ingresso della testa per ogni livello, secondo `mode`."""
        if self.mode == "single":
            return list(image_features)
        if reference_features is None:
            raise ValueError(f"La testa {self.mode} ha bisogno delle feature del riferimento.")
        if self.mode == "diff":
            return [(fi - fr).abs() for fi, fr in zip(image_features, reference_features)]
        return [torch.cat((fi, fr, (fi - fr).abs()), dim=1) for fi, fr in zip(image_features, reference_features)]

    def forward(self, image_features, reference_features=None):
        """Restituisce i logit della maschera, [B, 1, out_size, out_size]."""
        inputs = self.combine(image_features, reference_features)
        size = (self.fuse_size, self.fuse_size)
        fused = torch.cat([F.interpolate(reduce(x), size=size, mode="bilinear", align_corners=False)
                           for reduce, x in zip(self.reduce, inputs)], dim=1)
        logits = self.decoder(fused)
        return F.interpolate(logits, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
