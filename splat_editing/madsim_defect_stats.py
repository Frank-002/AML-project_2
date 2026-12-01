"""Statistiche dei difetti del test set di MAD-Sim, per oggetto e tipo: il riferimento per tarare i difetti sintetici.

Per ogni immagine in test/<tipo>/, con la sua maschera in ground_truth/<tipo>/, misura:

- area: in pixel e relativa alla sagoma dell'oggetto nella stessa immagine. Le camere del test set non sono alla
  distanza di quelle di training (su Cat l'oggetto occupa circa metà dei pixel), quindi la taratura confronta
  l'area relativa; "a scala training" è l'area relativa per la sagoma mediana delle immagini di training;
- forma: allungamento, compattezza e numero di pezzi della maschera;
- sagoma: se il difetto sporge sullo sfondo (bave e Missing spesso sì, macchie quasi mai);
- vernice, solo per le macchie: colore medio del centro della macchia, raggruppato per colore.

Del test set si usano solo queste statistiche aggregate, mai le immagini per il training (il TA ha confermato che
il test set si può guardare). calibrate.py misura i difetti sintetici con le stesse funzioni.

Esempio: python -m splat_editing.madsim_defect_stats
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from project_paths import project_path
from .check_masks import read_mask, read_rgb

DATA_ROOT = Path(project_path("MAD-Sim"))
OBJECTS = ("02Unicorn", "03Mallard", "07Owl", "16Cat")
CATEGORIES = ("Stains", "Burrs", "Missing")
OUTPUT = Path(__file__).parent / "calibration" / "madsim_defects.json"

# Lo sfondo di MAD-Sim è bianco: un pixel è sfondo se tutti i canali superano 0.95.
BACKGROUND = 0.95
# Anello di 3 px attorno alla maschera: il difetto è sulla sagoma se almeno il 20% dell'anello è sfondo
# (stesso criterio di generate.MIN_BURR_BACKGROUND).
RING = 3
SILHOUETTE_BACKGROUND = 0.2
# Il colore della vernice si misura a 2 px dal bordo della maschera, dove non si mescola con la plastica,
# e solo se lì restano almeno 5 pixel.
CORE_INSET = 2
MIN_CORE = 5
SQUARE = np.ones((3, 3), bool)
PERCENTILES = (10, 50, 90)


def silhouette(image):
    """Pixel dell'oggetto: tutto ciò che non è sfondo bianco."""
    return image.min(axis=2) <= BACKGROUND


def mask_shape(mask):
    """Allungamento (rapporto fra gli assi dei momenti secondi) e compattezza (4 pi area / perimetro^2)."""
    ys, xs = np.nonzero(mask)
    axes = np.sort(np.linalg.eigvalsh(np.cov(np.stack((xs, ys)).astype(float)))) if len(xs) > 2 else (1.0, 1.0)
    perimeter = (mask & ~ndimage.binary_erosion(mask, SQUARE)).sum()
    return math.sqrt(axes[1] / max(axes[0], 1e-6)), 4 * math.pi * mask.sum() / max(perimeter, 1) ** 2


def measure_defect(image, mask):
    """Misure di una maschera non vuota sull'immagine che la contiene."""
    ring = ndimage.binary_dilation(mask, SQUARE, iterations=RING) & ~mask
    elongation, compactness = mask_shape(mask)
    return dict(area=int(mask.sum()),
                # Nel Missing la parte tolta è sfondo: la sagoma intera è quella visibile più la maschera.
                relative_area=float(mask.sum() / (silhouette(image) | mask).sum()),
                elongation=elongation, compactness=compactness, pieces=ndimage.label(mask)[1],
                on_silhouette=bool((~silhouette(image)[ring]).mean() >= SILHOUETTE_BACKGROUND))


def paint_color(image, mask):
    """Colore medio del centro della macchia, oppure None se la macchia è troppo sottile per misurarlo."""
    core = ndimage.binary_erosion(mask, SQUARE, iterations=CORE_INSET)
    return image[core].mean(axis=0) if core.sum() >= MIN_CORE else None


def paint_name(color):
    """Nome del colore: grigio se i canali sono simili, altrimenti dai canali vicini al massimo."""
    top = color.max()
    if top - color.min() < 0.3 * top:
        return "grigio"
    high = tuple(bool(c > 0.75 * top) for c in color)
    return {(True, False, False): "rosso", (True, True, False): "giallo", (False, True, False): "verde",
            (False, False, True): "blu", (False, True, True): "ciano", (True, False, True): "magenta"}[high]


def percentiles(values, digits=4):
    """10°, 50° e 90° percentile, arrotondati per il file JSON."""
    return {f"p{q}": round(float(v), digits) for q, v in zip(PERCENTILES, np.percentile(values, PERCENTILES))}


def object_stats(data_root, obj):
    """Statistiche di un oggetto: sagoma mediana in training e, per ogni tipo, misure e vernici."""
    train = [silhouette(read_rgb(path)).sum() for path in sorted((data_root / obj / "train" / "good").glob("*.png"))]
    if not train:
        raise FileNotFoundError(f"nessuna immagine in {data_root / obj / 'train' / 'good'}")
    stats = {"train_silhouette": int(np.median(train))}
    for category in CATEGORIES:
        rows, paints = [], {}
        for path in sorted((data_root / obj / "test" / category).glob("*.png")):
            image = read_rgb(path)
            mask = read_mask(data_root / obj / "ground_truth" / category / f"{path.stem}_mask.png")
            if not mask.any():
                continue
            rows.append(measure_defect(image, mask))
            color = paint_color(image, mask) if category == "Stains" else None
            if color is not None:
                paints.setdefault(paint_name(color), []).append(color)
        if not rows:
            continue
        column = lambda key: [row[key] for row in rows]
        summary = {"images": len(rows), "area": percentiles(column("area"), 0),
                   "relative_area": percentiles(column("relative_area"), 6),
                   "train_area": percentiles(np.array(column("relative_area")) * stats["train_silhouette"], 0),
                   "elongation": percentiles(column("elongation"), 2),
                   "compactness": percentiles(column("compactness"), 2),
                   "pieces": percentiles(column("pieces"), 1),
                   "on_silhouette": round(float(np.mean(column("on_silhouette"))), 2)}
        if paints:
            measured = sum(len(colors) for colors in paints.values())
            summary["paints"] = [{"name": name, "color": [round(float(c), 2) for c in np.mean(colors, axis=0)],
                                  "share": round(len(colors) / measured, 2), "images": len(colors)}
                                 for name, colors in sorted(paints.items(), key=lambda item: -len(item[1]))]
        stats[category] = summary
    return stats


def print_report(all_stats):
    """Tabella leggibile: percentili 10/50/90 per le aree, mediane per la forma."""
    span = lambda p, scale=1, fmt="{:.0f}": " / ".join(fmt.format(p[f"p{q}"] * scale) for q in PERCENTILES)
    for obj, stats in all_stats.items():
        print(f"\n{obj}: sagoma mediana in training {stats['train_silhouette']} px")
        for category in CATEGORIES:
            if category not in stats:
                print(f"  {category:8s} nessuna immagine")
                continue
            s = stats[category]
            print(f"  {category:8s} {s['images']:3d} immagini | area {span(s['area'])} px"
                  f" | relativa {span(s['relative_area'], 1000, '{:.1f}')} per mille"
                  f" | a scala training {span(s['train_area'])} px")
            print(f"  {'':8s} allungamento {s['elongation']['p50']:.2f} | compattezza {s['compactness']['p50']:.2f}"
                  f" | pezzi {span(s['pieces'])} | sulla sagoma {s['on_silhouette']:.0%}")
            for paint in s.get("paints", []):
                red, green, blue = paint["color"]
                print(f"  {'':8s} vernice {paint['name']:8s} {paint['share']:4.0%} ({paint['images']} immagini):"
                      f" ({red:.2f}, {green:.2f}, {blue:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Misura i difetti del test set di MAD-Sim, per oggetto e tipo.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="cartella di MAD-Sim (default: MAD-Sim)")
    parser.add_argument("-c", "--objects", nargs="+", default=OBJECTS,
                        help="oggetti da misurare (default: 02Unicorn 03Mallard 07Owl 16Cat)")
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="file JSON dei risultati (default: splat_editing/calibration/madsim_defects.json)")
    args = parser.parse_args()
    results = {obj: object_stats(args.data_root, obj) for obj in args.objects}
    print_report(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nStatistiche salvate in {args.output}")
