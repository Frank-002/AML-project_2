"""EfficientNet-B4 congelata: la stessa rete e gli stessi livelli con cui SplatPose confronta le immagini.

In train_and_render.py la rete viene costruita con ModelHelper a partire da PAD_utils/config_effnet.yaml:
backbone efficientnet_b4, outlayers [1, 2, 3, 4]. update_config (utils_pose_est.py) traduce i livelli nei
blocchi [1, 5, 9, 21] con stride [2, 4, 8, 16] e canali [24, 32, 56, 160]; ModelHelper si ferma al backbone.
Qui si costruisce direttamente lo stesso modello, senza passare da utils_pose_est.py, che importa anche LoFTR e
moduli di scipy deprecati: su Colab basta PyTorch. selftest.py controlla che le feature coincidano con quelle
di ModelHelper quando quel modulo è importabile.

Le immagini vanno preparate come in train_and_render.py (tf_img): Resize(224) di un'immagine PIL, ToTensor,
Normalize con media e deviazione standard di ImageNet. `to_input` fa esattamente questo.
"""

from __future__ import annotations

import os

import torch
from torch import nn
from torchvision import transforms

from models.backbones.efficientnet import efficientnet_b4
from project_paths import project_path

# Pesi ImageNet di EfficientNet-B4: lo stesso file che il README chiede di copiare in retrieval/model/.
WEIGHTS = project_path("retrieval", "model", "efficientnet-b4-6ed6700e.pth")
WEIGHTS_URL = "https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b4-6ed6700e.pth"

# Livelli usati da SplatPose (vedi la docstring del modulo).
BLOCKS = (1, 5, 9, 21)
STRIDES = (2, 4, 8, 16)
CHANNELS = (24, 32, 56, 160)

INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Stesse operazioni di tf_img in train_and_render.py, a partire da un'immagine PIL.
to_input = transforms.Compose([
    transforms.Resize(INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def denormalize(batch):
    """Inversa della normalizzazione di ImageNet, per le figure: tensore [..., 3, H, W] in [0, 1]."""
    mean = batch.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = batch.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return (batch * std + mean).clamp(0, 1)


class FrozenEfficientNet(nn.Module):
    """Estrattore di feature congelato: restituisce le quattro mappe di feature usate da SplatPose.

    I parametri non ricevono gradiente e la rete resta sempre in modalità eval (anche dentro un modello in
    train), così le statistiche di batch normalization restano quelle di ImageNet, come in SplatPose.
    """

    def __init__(self, weights=WEIGHTS, pretrained=True):
        super().__init__()
        if pretrained and not os.path.isfile(weights):
            raise FileNotFoundError(
                f"{weights} non esiste. Scarica i pesi da {WEIGHTS_URL} e mettili lì "
                "(è lo stesso file che serve a SplatPose, vedi il README).")
        # Il modello si costruisce senza pesi e i pesi si caricano qui. Il caricamento del codice originale
        # (load_pretrained_weights) chiama torch.load senza argomenti: da PyTorch 2.6 torch.load accetta solo
        # file nel formato nuovo, mentre questo file è nel formato precedente a PyTorch 1.6 e fallisce (su
        # Colab, per esempio). Il file è quello ufficiale di EfficientNet-PyTorch, quindi si può leggere con
        # weights_only=False. Il risultato è lo stesso di from_pretrained: stessi pesi, nessuna chiave mancante.
        self.net = efficientnet_b4(pretrained=False, outblocks=list(BLOCKS), outstrides=list(STRIDES))
        if pretrained:
            state_dict = torch.load(weights, map_location="cpu", weights_only=False)
            result = self.net.load_state_dict(state_dict, strict=False)
            if result.missing_keys or result.unexpected_keys:
                raise RuntimeError(f"Pesi incompatibili: mancano {result.missing_keys}, "
                                   f"in più {result.unexpected_keys}")
        for parameter in self.net.parameters():
            parameter.requires_grad_(False)
        self.net.eval()

    def train(self, mode=True):
        # La rete congelata non passa mai in modalità train.
        super().train(mode)
        self.net.eval()
        return self

    @torch.no_grad()
    def forward(self, batch):
        """batch: [B, 3, 224, 224] normalizzato. Restituisce una lista di 4 tensori [B, C_l, 224/s_l, 224/s_l]."""
        return self.net(batch)["features"]


def extract(backbone, batch, use_amp=True):
    """Feature in float32. Su GPU il backbone gira in mezza precisione (nessun gradiente, quindi è sicuro)."""
    if use_amp and batch.is_cuda:
        with torch.autocast("cuda", dtype=torch.float16):
            features = backbone(batch)
        return [f.float() for f in features]
    return backbone(batch)
