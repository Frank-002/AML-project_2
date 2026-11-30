"""Confronto fra regole per costruire le maschere dei difetti sintetici.

La maschera è la soluzione che la testa della parte 3 impara a riprodurre: per ogni
pixel dice "qui c'è un difetto" oppure "qui no". Lo script ricostruisce le varianti
di generate.py e, per ogni vista, rende l'immagine difettosa, il riferimento sano e
la copertura sfumata delle gaussiane del difetto. Poi confronta diverse regole per
passare dalla copertura a una maschera binaria:

- copertura >= 0.5 (la regola attuale di generate.py), 0.3, 0.2, 0.1:
  i pixel dove il difetto si trova;
- differenza > 0.05, limitata ai pixel dove le gaussiane del difetto contribuiscono:
  i pixel dove il difetto si vede.

Ogni regola è misurata con mask_agreement di check_masks. La regola sulla
differenza misura la stessa cosa che definisce: alla propria soglia ottiene zero
per costruzione, quindi va giudicata con le figure e con le altre soglie.

Il dataset non viene modificato: lo script scrive solo le figure in
qualitative/mask_rules/, che a ogni esecuzione vengono sovrascritte.

Esempio: python -m splat_editing.compare_mask_rules
"""

import argparse

import numpy as np
from PIL import Image, ImageDraw
import torch

from gaussian_splatting.gaussian_renderer import render
from .check_masks import (FIGURE_THRESHOLD, THRESHOLDS, error_map, format_percent, format_span,
                          label_font, mask_agreement, pixel_difference, to_image, zoom_box)
from .generate import (DATA_DIR, MASK_COVERAGE, MODEL_DIR, OUTPUT_DIR, VARIANT_IDS, VIEWS,
                       build_variant, load_scene, render_coverage)


COVERAGE_THRESHOLDS = (0.5, 0.3, 0.2, 0.1)
DIFFERENCE_THRESHOLD = 0.05


def as_saved(image):
    """Converte un render 3xHxW in un array HxWx3 quantizzato come i PNG del dataset.

    generate.py salva con to_pil_image, che tronca a 8 bit (mul(255).byte()).
    Ripetere lo stesso passaggio rende le misure identiche a quelle di
    check_masks sui file salvati.
    """
    quantized = image.clamp(0, 1).mul(255).byte()
    return quantized.permute(1, 2, 0).cpu().numpy().astype(np.float32) / 255


def candidate_masks(defect, reference, coverage, coverage_thresholds, difference_threshold):
    """Maschere binarie ottenute con le diverse regole, nell'ordine in cui vengono riportate."""
    masks = {f"copertura >= {threshold:g}": coverage >= threshold for threshold in coverage_thresholds}
    # Solo dove contribuiscono le gaussiane del difetto, così un cambiamento con
    # un'altra causa non può entrare nella maschera.
    changed = pixel_difference(defect, reference) > difference_threshold
    masks[f"differenza > {difference_threshold:g}"] = changed & (coverage > 0)
    return masks


def save_rule_figure(path, defect, reference, masks, threshold):
    """Affianca l'immagine difettosa e la mappa degli errori di ogni regola, ingrandite sul difetto.

    Tutti i pannelli usano lo stesso riquadro, così le regole si confrontano a colpo d'occhio.
    """
    changed = pixel_difference(defect, reference) > threshold
    region = changed.copy()
    for mask in masks.values():
        region |= mask
    box = zoom_box(region)

    panels = [("difettosa", f"mappe a soglia {threshold:g}", defect)]
    for rule, mask in masks.items():
        measures = mask_agreement(defect, reference, mask, threshold)
        detail = (f"{measures['area']} px, fuori {format_percent(measures['missed'])}, "
                  f"ferma {format_percent(measures['extra'])}")
        panels.append((rule, detail, error_map(defect, mask, changed)))

    size, header = 400, 52
    font = label_font(18)
    figure = Image.new("RGB", (len(panels) * size, size + header), "white")
    draw = ImageDraw.Draw(figure)
    for column, (title, detail, array) in enumerate(panels):
        # NEAREST lascia i pixel netti: serve vedere esattamente dove passa il bordo.
        figure.paste(to_image(array).crop(box).resize((size, size), Image.NEAREST), (column * size, header))
        draw.text((column * size + 6, 4), title, fill="black", font=font)
        draw.text((column * size + 6, 26), detail, fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.save(path)


@torch.no_grad()
def compare_rules(variant_ids, views, coverage_thresholds, difference_threshold, figure_threshold,
                  model_dir=MODEL_DIR, data_dir=DATA_DIR, output_dir=OUTPUT_DIR):
    """Misura ogni regola su ogni vista in cui la regola attuale vede il difetto.

    Restituisce le righe misurate (categoria, nome, {regola: {soglia: misure}}) e
    le viste escluse con la loro copertura massima.
    """
    clean, cameras, pipeline, background = load_scene(model_dir, data_dir, views)
    black = torch.zeros_like(background)
    references = {idx: as_saved(render(camera, clean, pipeline, background)["render"])
                  for idx, camera in cameras.items()}
    figures = output_dir / "qualitative" / "mask_rules"

    rows, skipped = [], []
    for variant_id in variant_ids:
        category, edited, mask_splat, mask_selected = build_variant(clean, variant_id)
        coverages = render_coverage(mask_splat, mask_selected, cameras, pipeline, black)
        for idx, camera in cameras.items():
            name = f"{variant_id}_view_{idx:03d}"
            coverage = coverages[idx].cpu().numpy()
            # Stesso criterio di generate.py: la vista entra nel dataset solo se la
            # regola attuale vede il difetto, così i campioni sono gli stessi di check_masks.
            if not (coverage >= MASK_COVERAGE).any():
                skipped.append((category, name, float(coverage.max())))
                continue
            defect = as_saved(render(camera, edited, pipeline, background)["render"])
            masks = candidate_masks(defect, references[idx], coverage, coverage_thresholds, difference_threshold)
            measures = {rule: {t: mask_agreement(defect, references[idx], mask, t) for t in THRESHOLDS}
                        for rule, mask in masks.items()}
            rows.append((category, name, measures))
            save_rule_figure(figures / category / f"{name}.png", defect, references[idx], masks, figure_threshold)
    return rows, skipped


def print_report(rows, skipped):
    """Stampa le misure per campione e, per categoria, gli intervalli minimo-massimo di ogni regola."""
    rules = list(rows[0][2])
    rule_width = max(len(rule) for rule in rules) + 2
    columns = "".join(f"{t:>6.2f}" for t in THRESHOLDS)
    block = 6 * len(THRESHOLDS)
    header = (f"{'':{rule_width + 6}s}{'fuori maschera':>{block}s}  {'maschera ferma':>{block}s}\n"
              f"{'regola':{rule_width}s}{'area':>6s}{columns}  {columns}")

    print(header)
    for category, name, measures in rows:
        print(f"\n{category}/{name}")
        for rule in rules:
            values = measures[rule]
            missed = "".join(f"{format_percent(values[t]['missed']):>6s}" for t in THRESHOLDS)
            extra = "".join(f"{format_percent(values[t]['extra']):>6s}" for t in THRESHOLDS)
            print(f"{rule:{rule_width}s}{values[THRESHOLDS[0]]['area']:6d}{missed}  {extra}")

    span_columns = "".join(f"{t:>10.2f}" for t in THRESHOLDS)
    print("\nPer categoria (minimo-massimo sui campioni)")
    print(f"{'regola':{rule_width}s}{'area':>12s}  fuori maschera{span_columns}  maschera ferma{span_columns}")
    for category in sorted({category for category, _, _ in rows}):
        selected = [measures for other, _, measures in rows if other == category]
        print(f"{category} ({len(selected)} campioni)")
        for rule in rules:
            areas = [measures[rule][THRESHOLDS[0]]["area"] for measures in selected]
            missed = "".join(f"{format_span([m[rule][t]['missed'] for m in selected]):>10s}" for t in THRESHOLDS)
            extra = "".join(f"{format_span([m[rule][t]['extra'] for m in selected]):>10s}" for t in THRESHOLDS)
            print(f"{rule:{rule_width}s}{f'{min(areas)}-{max(areas)}':>12s}  {'':14s}{missed}  {'':14s}{extra}")

    if skipped:
        print("\nViste escluse, con il difetto nascosto per la regola attuale:")
        for category, name, max_coverage in skipped:
            print(f"  {category}/{name}: copertura massima {max_coverage:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Confronta regole diverse per le maschere dei difetti sintetici.")
    parser.add_argument("--variants", nargs="+", choices=VARIANT_IDS, default=VARIANT_IDS,
                        help="varianti da confrontare (default: tutte)")
    parser.add_argument("--views", nargs="+", type=int, default=VIEWS,
                        help="indici delle viste di training (default: quelle del dataset)")
    parser.add_argument("--coverage-thresholds", nargs="+", type=float, default=COVERAGE_THRESHOLDS,
                        help="soglie di copertura da confrontare (default: 0.5 0.3 0.2 0.1)")
    parser.add_argument("--difference-threshold", type=float, default=DIFFERENCE_THRESHOLD,
                        help="soglia della regola sulla differenza (default: 0.05)")
    parser.add_argument("--figure-threshold", type=float, default=FIGURE_THRESHOLD,
                        help="soglia usata nelle mappe delle figure (default: 0.05)")
    args = parser.parse_args()
    measured, excluded = compare_rules(args.variants, args.views, args.coverage_thresholds,
                                       args.difference_threshold, args.figure_threshold)
    print_report(measured, excluded)
    print(f"\nFigure in {OUTPUT_DIR / 'qualitative' / 'mask_rules'}")
