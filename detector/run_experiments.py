"""Esperimenti della parte 3: ogni griglia risponde a una domanda della consegna.

    main      Tabella 2: single-stream e two-stream addestrate sull'oggetto, valutate sullo stesso oggetto,
              con più seed (media e deviazione standard), accanto a SplatPose.
    types     "Quali tipi di difetto sintetico aiutano? Come va su tipi mai visti?": addestramento su un solo
              tipo o su tutti tranne uno, metriche per tipo di difetto reale.
    scaling   "Quante immagini sintetiche servono?": numero crescente di difetti diversi (ognuno con tutte le sue
              viste), a parità di passi di addestramento e di viste sane.
    cross     "Un modello addestrato su un oggetto funziona su un altro?": le teste di main valutate su tutti
              gli oggetti, più l'addestramento su tre oggetti e il test sul quarto (leave-one-object-out).
    realism   Perché il trasferimento funziona o no: dal sintetico "ingenuo" (rendering, riferimento allineato,
              nessun esempio sano) alla versione completa (immagine reale con il difetto incollato, esempi sani,
              riferimento disallineato), un ingrediente alla volta.

La configurazione di main va fissata prima di guardare i risultati: types, scaling, cross e realism servono a
rispondere alle domande della consegna, non a scegliere la configurazione, perché misurano sul test set.

    summary   Stampa le tabelle di tutte le griglie già eseguite e scrive results/detector_table2.md.

Ogni addestramento ha la sua cartella in MAD-Sim_3dgs/detector_runs/<griglia>/<nome>: le esecuzioni complete
vengono saltate, quindi lo script si può interrompere e rilanciare (anche su Colab dopo una disconnessione,
se la cartella dei dati sta su Google Drive). I risultati vanno in results/detector_<griglia>.csv.

Esempi:
    python -m detector.run_experiments main -c 02Unicorn 03Mallard 07Owl 16Cat --seeds 0 1 2
    python -m detector.run_experiments types -c 02Unicorn
    python -m detector.run_experiments scaling -c 02Unicorn --dry_run     (elenca soltanto gli addestramenti)
    python -m detector.run_experiments summary
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import traceback

from project_paths import project_path
from .data import CATEGORIES, OBJECTS, Augmentation
from .evaluate import compare_figure, evaluate_run
from .train import RUNS_ROOT, TrainConfig, load_rows, train

RESULTS_DIR = Path(project_path("results"))
MODES = ("single", "two")
# Valori del paper (Tabella 1 della consegna), in percentuale: image AUROC, pixel AUROC.
PAPER = {"02Unicorn": (97.9, 99.6), "03Mallard": (97.4, 99.7), "07Owl": (86.8, 99.2), "16Cat": (82.4, 99.3)}
TYPE_SUBSETS = {
    "only_Stains": ["Stains"], "only_Burrs": ["Burrs"], "only_Missing": ["Missing"],
    "no_Stains": ["Burrs", "Missing"], "no_Burrs": ["Stains", "Missing"], "no_Missing": ["Stains", "Burrs"],
}
SIZES = (6, 12, 24, 48, 96, 192, None)  # difetti diversi, sommando i tre tipi; None = tutti
NO_JITTER = {**asdict(Augmentation()), "jitter_prob": 0.0}
REALISM = {
    "1_render_aligned": dict(image_source="render", neg_ratio=0.0, augmentation=NO_JITTER),
    "2_render_aligned_neg": dict(image_source="render", neg_ratio=0.5, augmentation=NO_JITTER),
    "3_render_jitter_neg": dict(image_source="render", neg_ratio=0.5),
    "4_composite_jitter_neg": dict(image_source="composite", neg_ratio=0.5),
}


def count_defects(obj, base):
    """Numero di difetti diversi disponibili per l'addestramento su un oggetto."""
    rows = load_rows(TrainConfig(**{**base, "objects": [obj]}))
    return len({(r["category"], r["variant"]) for r in rows if r["split"] == "train" and r["category"] != "good"})


def plan(experiment, objects, seeds, modes, available=None):
    """Elenco di (nome, modifiche alla configurazione, oggetti di valutazione, salva le mappe).

    available: per scaling, oggetto -> difetti disponibili; le dimensioni che li superano si saltano.
    """
    entries = []
    if experiment == "main":
        for obj in objects:
            for mode in modes:
                for seed in seeds:
                    entries.append((f"{mode}_{obj}_seed{seed}", dict(objects=[obj], mode=mode, seed=seed), [obj],
                                    seed == seeds[0]))
    elif experiment == "types":
        for obj in objects:
            for mode in modes:
                for subset, categories in TYPE_SUBSETS.items():
                    for seed in seeds:
                        entries.append((f"{mode}_{obj}_{subset}_seed{seed}",
                                        dict(objects=[obj], mode=mode, categories=categories, seed=seed), [obj], False))
    elif experiment == "scaling":
        for obj in objects:
            for mode in modes:
                for size in [s for s in SIZES if s is None or available is None or s < available[obj]]:
                    for seed in seeds:
                        label = "all" if size is None else f"{size:04d}"
                        entries.append((f"{mode}_{obj}_n{label}_seed{seed}",
                                        dict(objects=[obj], mode=mode, max_defects=size, seed=seed), [obj], False))
    elif experiment == "cross":
        for target in objects:
            sources = [o for o in objects if o != target]
            for mode in modes:
                for seed in seeds:
                    entries.append((f"{mode}_without_{target}_seed{seed}",
                                    dict(objects=sources, mode=mode, seed=seed), [target], False))
    elif experiment == "realism":
        for obj in objects:
            for mode in modes:
                for variant, overrides in REALISM.items():
                    for seed in seeds:
                        entries.append((f"{mode}_{obj}_{variant}_seed{seed}",
                                        dict(objects=[obj], mode=mode, seed=seed, **overrides), [obj], False))
    else:
        raise ValueError(f"griglia sconosciuta: {experiment}")
    return entries


def run(experiment, objects, seeds, modes, base, device=None, dry_run=False):
    """Esegue (o riprende) una griglia. Un'esecuzione che fallisce viene segnalata e si passa alla successiva."""
    available = {obj: count_defects(obj, base) for obj in objects} if experiment == "scaling" else None
    entries = plan(experiment, objects, seeds, modes, available)
    if dry_run:
        print("\n".join(name for name, *_ in entries) + f"\n{len(entries)} addestramenti")
        return
    failures = []
    for k, (name, overrides, eval_objects, save_maps) in enumerate(entries, 1):
        run_dir = RUNS_ROOT / experiment / name
        print(f"\n[{k}/{len(entries)}] {experiment}/{name}", flush=True)
        try:
            train(TrainConfig(**{**base, **overrides}), run_dir, device)
            evaluate_run(run_dir, eval_objects, device=device, save_maps=save_maps)
        except Exception as error:  # noqa: BLE001 - si continua con le altre esecuzioni
            traceback.print_exc()
            failures.append((name, repr(error)))
    if experiment == "main":
        # Le teste di main valutate anche sugli altri oggetti: la matrice "addestrato su A, testato su B".
        for obj in objects:
            for mode in modes:
                run_dir = RUNS_ROOT / "main" / f"{mode}_{obj}_seed{seeds[0]}"
                if (run_dir / "done.json").is_file():
                    try:
                        evaluate_run(run_dir, list(objects), device=device, figure=False)
                    except Exception as error:  # noqa: BLE001 - la tabella principale si scrive comunque
                        traceback.print_exc()
                        failures.append((f"{run_dir.name} sugli altri oggetti", repr(error)))
        for obj in objects:
            runs = [RUNS_ROOT / "main" / f"{mode}_{obj}_seed{seeds[0]}" for mode in modes]
            if all((r / f"maps_{obj}_seed0.npz").is_file() for r in runs):
                print("Figura di confronto:", compare_figure(runs, obj))
    collect(experiment)
    if failures:
        print("\nEsecuzioni non riuscite:")
        for name, error in failures:
            print(f"    {name}: {error}")


def collect(experiment):
    """Riunisce i file eval_*.json di una griglia in results/detector_<griglia>.csv (una riga per valutazione)."""
    rows = []
    for path in sorted((RUNS_ROOT / experiment).glob("*/eval_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        done = json.loads((path.parent / "done.json").read_text(encoding="utf-8"))
        row = {"experiment": experiment, "run": result["run"], "mode": result["mode"],
               "train_objects": "+".join(result["train_objects"]), "object": result["object"],
               "categories": "+".join(result["categories"] or CATEGORIES), "image_source": result["image_source"],
               "train_defects": done["train_defects"], "train_images": done["train_positives"],
               "val_images": done["val_images"], "train_seed": result["train_seed"],
               "best_epoch": result["best_epoch"]}
        for prefix, metrics, per_category in (("", result["metrics"], result["per_category"]),
                                              ("splatpose_", result["splatpose"]["metrics"],
                                               result["splatpose"]["per_category"])):
            for key in ("image_auroc", "pixel_auroc", "aupro"):
                row[prefix + key] = metrics.get(key, "")
            for category in CATEGORIES:
                for key in ("image_auroc", "pixel_auroc"):
                    row[f"{prefix}{category}_{key}"] = per_category.get(category, {}).get(key, "")
        rows.append(row)
    if not rows:
        return None
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / f"detector_{experiment}.csv"
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} valutazioni in {output}")
    return rows


def _mean_std(values):
    values = [100 * float(v) for v in values if v != ""]
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{statistics.mean(values):.1f} ± {statistics.pstdev(values):.1f}"


def _mean(values):
    values = [100 * float(v) for v in values if v != ""]
    return statistics.mean(values) if values else float("nan")


def table2(rows, objects=OBJECTS):
    """Tabella 2 della consegna in Markdown: SplatPose (paper e nostro, seed 0), single e two-stream."""
    own = [r for r in rows if r["object"] in r["train_objects"].split("+") and "+" not in r["train_objects"]]
    lines = ["| Oggetto | Image AUROC SplatPose [3] | SplatPose (nostro) | Solo immagine | Immagine + rif. "
             "| Pixel AUROC SplatPose [3] | SplatPose (nostro) | Solo immagine | Immagine + rif. |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    means = {key: [] for key in range(8)}
    for obj in objects:
        subset = [r for r in own if r["object"] == obj]
        if not subset:
            continue
        cells = [PAPER[obj][0], _mean([subset[0]["splatpose_image_auroc"]])]
        texts = [f"{PAPER[obj][0]:.1f}", f"{cells[1]:.1f}"]
        for mode in MODES:
            values = [r["image_auroc"] for r in subset if r["mode"] == mode]
            texts.append(_mean_std(values))
            cells.append(_mean(values))
        cells += [PAPER[obj][1], _mean([subset[0]["splatpose_pixel_auroc"]])]
        texts += [f"{PAPER[obj][1]:.1f}", f"{cells[5]:.1f}"]
        for mode in MODES:
            values = [r["pixel_auroc"] for r in subset if r["mode"] == mode]
            texts.append(_mean_std(values))
            cells.append(_mean(values))
        for key, value in enumerate(cells):
            means[key].append(value)
        lines.append(f"| {obj} | " + " | ".join(texts) + " |")
    if means[0]:
        lines.append("| Media | " + " | ".join(f"{statistics.mean(v):.1f}" for v in means.values()) + " |")
    return "\n".join(lines)


def print_pivot(rows, row_key, column_key, value, title):
    """Tabellina: media su oggetti e seed di `value` (in percentuale) per ogni coppia (riga, colonna)."""
    row_values = sorted({row_key(r) for r in rows}, key=str)
    column_values = sorted({column_key(r) for r in rows})  # numeri in ordine numerico, nomi in ordine alfabetico
    print(f"\n{title}")
    print(f"{'':28s}" + "".join(f"{str(c):>16s}" for c in column_values))
    for rv in row_values:
        cells = []
        for cv in column_values:
            values = [r[value] for r in rows if row_key(r) == rv and column_key(r) == cv and r[value] != ""]
            cells.append(f"{_mean(values):16.1f}" if values else f"{'–':>16s}")
        print(f"{str(rv):28s}" + "".join(cells))


def summary():
    """Tabelle di tutte le griglie già eseguite (rilegge i CSV, rigenerandoli dai file eval_*.json)."""
    tables = {}
    for experiment in ("main", "types", "scaling", "cross", "realism"):
        rows = collect(experiment)
        if rows:
            tables[experiment] = rows
    if "main" in tables:
        text = table2(tables["main"])
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "detector_table2.md").write_text(text + "\n", encoding="utf-8")
        print("\nTabella 2 (in results/detector_table2.md)\n" + text)
        cross = [r for r in tables["main"] if r["train_seed"] in ("0", 0)]
        print_pivot(cross, lambda r: f"{r['mode']} da {r['train_objects']}", lambda r: r["object"], "image_auroc",
                    "Addestrato su (riga), testato su (colonna): image AUROC, seed 0")
    if "types" in tables:
        for category in CATEGORIES:
            for key, label in (("image_auroc", "image AUROC"), ("pixel_auroc", "pixel AUROC")):
                print_pivot(tables["types"], lambda r: f"{r['mode']} {r['categories']}", lambda r: r["object"],
                            f"{category}_{key}", f"Tipi di addestramento: {label} sui difetti reali {category}")
    if "scaling" in tables:
        print_pivot(tables["scaling"], lambda r: f"{r['mode']} {r['object']}",
                    lambda r: int(r["train_defects"]), "image_auroc",
                    "Difetti diversi in addestramento (colonna): image AUROC")
    if "cross" in tables:
        print_pivot(tables["cross"], lambda r: r["mode"], lambda r: r["object"], "image_auroc",
                    "Addestrato sugli altri tre oggetti, testato su (colonna): image AUROC")
    if "realism" in tables:
        print_pivot(tables["realism"], lambda r: r["run"].split("_seed")[0].split("_", 2)[-1],
                    lambda r: r["mode"], "image_auroc", "Ingredienti del sintetico (riga): image AUROC medio")
        print_pivot(tables["realism"], lambda r: r["run"].split("_seed")[0].split("_", 2)[-1],
                    lambda r: r["mode"], "pixel_auroc", "Ingredienti del sintetico (riga): pixel AUROC medio")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Griglie di esperimenti della parte 3.")
    parser.add_argument("experiment", choices=("main", "types", "scaling", "cross", "realism", "summary"))
    parser.add_argument("-c", "--objects", nargs="+", default=list(OBJECTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="seed di addestramento (default: 0 1 2 per main, 0 per le altre griglie)")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=("single", "two", "diff"))
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--steps_per_epoch", type=int, default=TrainConfig.steps_per_epoch)
    parser.add_argument("--batch_size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--num_workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--image_source", choices=("render", "composite"), default=TrainConfig.image_source)
    parser.add_argument("--synthetic_root", default=TrainConfig.synthetic_root)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry_run", action="store_true", help="elenca gli addestramenti senza eseguirli")
    args = parser.parse_args()
    if args.experiment == "summary":
        summary()
    else:
        seeds = args.seeds or ([0, 1, 2] if args.experiment == "main" else [0])
        base = dict(epochs=args.epochs, steps_per_epoch=args.steps_per_epoch, batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    image_source=args.image_source, synthetic_root=args.synthetic_root)
        run(args.experiment, args.objects, seeds, args.modes, base, args.device, args.dry_run)
