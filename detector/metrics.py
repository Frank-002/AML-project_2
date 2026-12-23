"""Metriche della parte 3, calcolate con lo stesso codice di SplatPose (train_and_render.py).

In train_and_render.py, dopo aver calcolato le mappe:
    1. ogni mappa viene smussata con un filtro gaussiano di sigma 4;
    2. tutte le mappe vengono normalizzate insieme (min-max globale sull'intera valutazione);
    3. pixel AUROC = roc_auc_score sui pixel di tutte le immagini, con le maschere ridimensionate a 224 (NEAREST);
    4. AUPRO con aupro.calculate_au_pro_au_roc (limite di integrazione 0.3);
    5. punteggio di un'immagine = massimo della sua mappa; image AUROC con le etichette delle cartelle
       (good = 0, qualunque difetto = 1).
`evaluate_maps` ripete i passi 2-5; il passo 1 è in `smooth_maps`, perché le mappe salvate da SplatPose
(anomaly_map.npy) sono già smussate e normalizzate. La normalizzazione globale non cambia nessuna delle metriche
(sono tutte invarianti a una trasformazione crescente applicata a tutti i pixel), ma la si tiene per avere gli
stessi numeri anche nei punteggi esportati.

In più `per_category_metrics` calcola le stesse metriche per tipo di difetto: immagini good più le immagini
di un solo tipo. Servono per le domande della consegna sui tipi di difetto.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import average_precision_score, roc_auc_score

from aupro import calculate_au_pro_au_roc

SPLATPOSE_SIGMA = 4


def smooth_maps(maps, sigma=SPLATPOSE_SIGMA):
    """Filtro gaussiano su ogni mappa, come in train_and_render.py. sigma=0 lascia le mappe come sono."""
    maps = np.asarray(maps, dtype=np.float32)
    if not sigma:
        return maps
    return np.stack([gaussian_filter(m, sigma=sigma) for m in maps])


def normalize_global(maps):
    """Min-max su tutte le mappe insieme, come in train_and_render.py."""
    maps = np.asarray(maps, dtype=np.float64)
    low, high = maps.min(), maps.max()
    if high <= low:
        return np.zeros_like(maps)
    return (maps - low) / (high - low)


def evaluate_maps(maps, masks, labels, with_aupro=True):
    """Metriche di SplatPose per un insieme di mappe.

    maps: [N, H, W] punteggi (più alto = più anomalo); masks: [N, H, W] maschere (diverso da 0 = difetto);
    labels: [N] etichette delle cartelle (0 = good). Restituisce un dizionario con valori fra 0 e 1.
    """
    maps = normalize_global(maps)
    masks = (np.asarray(masks) > 0).astype(np.uint8)
    labels = np.asarray(labels)
    if maps.shape != masks.shape or maps.ndim != 3 or len(labels) != len(maps):
        raise ValueError(f"Forme incompatibili: mappe {maps.shape}, maschere {masks.shape}, etichette {labels.shape}")
    result = {}
    image_scores = maps.reshape(len(maps), -1).max(axis=1)
    is_anomaly = labels != 0
    if is_anomaly.any() and (~is_anomaly).any():
        result["image_auroc"] = float(roc_auc_score(is_anomaly, image_scores))
    if masks.any() and not masks.all():
        result["pixel_auroc"] = float(roc_auc_score(masks.ravel(), maps.ravel()))
        if with_aupro:
            au_pro, au_roc_masks, _, _ = calculate_au_pro_au_roc(masks, maps)
            result["aupro"] = float(au_pro)
            result["image_auroc_from_masks"] = float(au_roc_masks)
    return result


def per_category_metrics(maps, masks, labels, categories, with_aupro=True):
    """Metriche per tipo di difetto: per ogni tipo, le immagini good più quelle di quel tipo."""
    categories = np.asarray(categories)
    good = categories == "good"
    result = {}
    for category in sorted(set(categories) - {"good"}):
        subset = good | (categories == category)
        result[category] = evaluate_maps(np.asarray(maps)[subset], np.asarray(masks)[subset],
                                         np.asarray(labels)[subset], with_aupro=with_aupro)
    return result


def validation_metrics(probabilities, masks):
    """Metriche rapide per la validazione sul sintetico (niente AUPRO, che è lento).

    pixel_ap: average precision sui pixel, più sensibile dell'AUROC quando i pixel di difetto sono pochi;
    pixel_auroc e image_auroc come sopra (punteggio dell'immagine = massimo della mappa).
    """
    probabilities = np.asarray(probabilities, dtype=np.float32)
    masks = np.asarray(masks) > 0
    result = {}
    if masks.any() and not masks.all():
        result["pixel_ap"] = float(average_precision_score(masks.ravel(), probabilities.ravel()))
        result["pixel_auroc"] = float(roc_auc_score(masks.ravel(), probabilities.ravel()))
    has_defect = masks.reshape(len(masks), -1).any(axis=1)
    if has_defect.any() and (~has_defect).any():
        result["image_auroc"] = float(roc_auc_score(has_defect, probabilities.reshape(len(masks), -1).max(axis=1)))
    return result
