"""Ricalcola le metriche di SplatPose dalle mappe esportate e le confronta con summary.json.

È il primo controllo da fare quando si ricevono le cartelle evaluation_*: se i numeri coincidono, il loader del
test set (data.MadSimTest) e le metriche della parte 3 (metrics.py) leggono e calcolano esattamente come
train_and_render.py. Scrive anche le metriche di SplatPose per tipo di difetto, che servono nel report.

Esempio: python -m detector.check_splatpose -c 02Unicorn 03Mallard 07Owl 16Cat -seed 0
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

from project_paths import project_path
from .data import OBJECTS, MadSimTest, find_evaluation_dir
from .metrics import evaluate_maps, per_category_metrics

TOLERANCE = 1e-6
KEYS = ("image_auroc", "pixel_auroc", "aupro")


def check(obj, seed=0, eval_dir=None):
    """(righe per il CSV, vero se le metriche coincidono con summary.json)."""
    dataset = MadSimTest(Path(eval_dir) if eval_dir else find_evaluation_dir(obj, seed), load_images=False)
    maps, masks = dataset.splatpose_maps(), dataset.masks()
    recomputed = evaluate_maps(maps, masks, dataset.labels)
    saved = dataset.summary["metrics"]
    ok = True
    print(f"{obj} (seed {seed}, {len(dataset)} immagini, {dataset.root})")
    for key in KEYS:
        difference = abs(recomputed[key] - saved[key])
        ok &= difference <= TOLERANCE
        print(f"    {key:12s} summary.json {100 * saved[key]:7.3f}   ricalcolata {100 * recomputed[key]:7.3f}   "
              f"{'ok' if difference <= TOLERANCE else 'DIVERSA'}")
    rows = [{"class": obj, "seed": seed, "category": "all", "images": len(dataset),
             **{key: recomputed[key] for key in KEYS}}]
    for category, metrics in per_category_metrics(maps, masks, dataset.labels, dataset.categories).items():
        count = sum(1 for c in dataset.categories if c == category)
        rows.append({"class": obj, "seed": seed, "category": category, "images": count,
                     **{key: metrics.get(key, float("nan")) for key in KEYS}})
        print(f"    {category:8s} ({count:3d} img + good)  image AUROC {100 * metrics['image_auroc']:.1f}  "
              f"pixel AUROC {100 * metrics['pixel_auroc']:.1f}  AUPRO {100 * metrics['aupro']:.1f}")
    return rows, ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Controlla i numeri di SplatPose ricalcolati dalle mappe esportate.")
    parser.add_argument("-c", "--objects", nargs="+", default=list(OBJECTS))
    parser.add_argument("-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None,
                        help="CSV con le metriche per tipo (default: results/splatpose_per_category_seed<seed>.csv)")
    args = parser.parse_args()
    all_rows, all_ok = [], True
    for name in args.objects:
        rows, ok = check(name, args.seed)
        all_rows += rows
        all_ok &= ok
    output = args.output or Path(project_path("results", f"splatpose_per_category_seed{args.seed}.csv"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nMetriche per tipo salvate in {output}")
    if not all_ok:
        print("ATTENZIONE: alcune metriche non coincidono con summary.json")
        sys.exit(1)
    print("Tutte le metriche coincidono con summary.json.")
