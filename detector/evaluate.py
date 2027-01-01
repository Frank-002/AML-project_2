"""Valutazione di una testa addestrata sui difetti reali del test set di MAD-Sim, accanto a SplatPose.

Per ogni oggetto:
    1. si leggono immagini di test, riferimenti alla posa stimata, maschere e mappe di SplatPose dalla
       valutazione della baseline (data.MadSimTest), quindi con le stesse pose e gli stessi riferimenti;
    2. la testa produce una mappa di probabilità 224x224 per ogni immagine;
    3. le mappe vengono smussate come quelle di SplatPose (sigma 4) e valutate con le stesse metriche
       (metrics.evaluate_maps), in totale e per tipo di difetto;
    4. si scrivono eval_<oggetto>_seed<seed>.json nella cartella dell'esecuzione e una figura qualitativa
       (immagine, riferimento, SplatPose, testa, maschera vera).
Le metriche di SplatPose vengono ricalcolate sulle stesse immagini e salvate nello stesso file, così il
confronto è sempre fra numeri ottenuti nello stesso modo.

Esempi:
    python -m detector.evaluate MAD-Sim_3dgs/detector_runs/two_composite_02Unicorn_seed0
    python -m detector.evaluate <run> -c 02Unicorn 03Mallard 07Owl 16Cat     (anche su altri oggetti)
    python -m detector.evaluate --compare <run_single> <run_two> -c 02Unicorn  (figura con le due teste)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from torch.utils.data import DataLoader

from .backbone import FrozenEfficientNet
from .data import MadSimTest, find_evaluation_dir
from .inference import load_checkpoint, pick_device, predict
from .metrics import SPLATPOSE_SIGMA, evaluate_maps, normalize_global, per_category_metrics, smooth_maps


def result_path(run_dir, obj, seed):
    return Path(run_dir) / f"eval_{obj}_seed{seed}.json"


def maps_path(run_dir, obj, seed):
    return Path(run_dir) / f"maps_{obj}_seed{seed}.npz"


def splatpose_metrics(dataset, masks):
    """Metriche di SplatPose sulle immagini del dataset, totali e per tipo."""
    maps = dataset.splatpose_maps()
    return {"metrics": evaluate_maps(maps, masks, dataset.labels),
            "per_category": per_category_metrics(maps, masks, dataset.labels, dataset.categories)}


def evaluate_run(run_dir, objects=None, seed=0, sigma=SPLATPOSE_SIGMA, device=None, save_maps=False,
                 figure=True, eval_dirs=None, force=False, batch_size=16, verbose=True):
    """Valuta la testa di run_dir sugli oggetti dati (default: quelli su cui è stata addestrata).

    eval_dirs: dizionario oggetto -> cartella evaluation_* (default: data.find_evaluation_dir).
    Restituisce la lista dei risultati (uno per oggetto). Un oggetto già valutato viene riletto, a meno di force.
    """
    run_dir = Path(run_dir)
    device = pick_device(device)
    head = config = backbone = None
    results = []
    for obj in objects or json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["objects"]:
        out = result_path(run_dir, obj, seed)
        if out.is_file() and not force and (not save_maps or maps_path(run_dir, obj, seed).is_file()):
            results.append(json.loads(out.read_text(encoding="utf-8")))
            continue
        if head is None:
            head, config, checkpoint = load_checkpoint(run_dir / "best.pt", device)
            backbone = FrozenEfficientNet(config["backbone_weights"], pretrained=config["pretrained_backbone"]).to(device)
        evaluation_dir = Path((eval_dirs or {}).get(obj) or find_evaluation_dir(obj, seed))
        dataset = MadSimTest(evaluation_dir)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        probabilities = predict(backbone, head, loader, device)
        maps = smooth_maps(probabilities, sigma)
        masks = dataset.masks()
        result = {
            "run": run_dir.name, "object": obj, "seed": seed, "mode": config["mode"],
            "train_objects": config["objects"], "categories": config["categories"],
            "image_source": config["image_source"], "max_positives": config["max_positives"],
            "train_seed": config["seed"], "best_epoch": checkpoint["epoch"], "sigma": sigma,
            "evaluation_dir": str(evaluation_dir), "images": len(dataset),
            "metrics": evaluate_maps(maps, masks, dataset.labels),
            "per_category": per_category_metrics(maps, masks, dataset.labels, dataset.categories),
            "splatpose": splatpose_metrics(dataset, masks),
        }
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if save_maps:
            np.savez_compressed(maps_path(run_dir, obj, seed), maps=maps.astype(np.float16),
                                names=np.array(dataset.names))
        if figure:
            qualitative_figure(dataset, {"SplatPose": dataset.splatpose_maps(), f"testa {config['mode']}": maps},
                               masks, run_dir / f"examples_{obj}_seed{seed}.png", title=f"{obj} - {run_dir.name}")
        if verbose:
            print(format_result(result))
        results.append(result)
    return results


def format_result(result):
    """Riga di riepilogo: testa contro SplatPose, in percentuale."""
    mine, theirs = result["metrics"], result["splatpose"]["metrics"]
    text = f"{result['object']} ({result['run']}): "
    for key, name in (("image_auroc", "image AUROC"), ("pixel_auroc", "pixel AUROC"), ("aupro", "AUPRO")):
        if key in mine:
            text += f"{name} {100 * mine[key]:.1f} (SplatPose {100 * theirs.get(key, float('nan')):.1f})  "
    return text


def pick_examples(dataset, per_category=2, seed=0):
    """Indici delle immagini da mostrare: per ogni tipo (good compreso) alcune a caso, sempre le stesse."""
    rng = np.random.default_rng(seed)
    categories = np.asarray(dataset.categories)
    picks = []
    for category in ["good"] + sorted(set(categories) - {"good"}):
        candidates = np.flatnonzero(categories == category)
        if len(candidates):
            picks += sorted(rng.choice(candidates, size=min(per_category, len(candidates)), replace=False).tolist())
    return picks


def qualitative_figure(dataset, methods, masks, path, picks=None, title=None):
    """Figura con una riga per immagine: input, riferimento, una mappa per metodo, maschera vera.

    methods: dizionario nome -> mappe [N, 224, 224]. Ogni metodo è normalizzato sull'intera valutazione,
    con la stessa scala di colori per tutte le immagini (come heatmap.png di evaluation_export.py), così una
    mappa chiara su un'immagine sana è un falso allarme vero e non un effetto della scala.
    """
    if dataset.images is None:
        raise ValueError("Per le figure serve MadSimTest con load_images=True")
    picks = pick_examples(dataset) if picks is None else picks
    normalized = {name: normalize_global(maps) for name, maps in methods.items()}
    columns = 3 + len(methods)
    figure = Figure(figsize=(2.2 * columns, 2.2 * len(picks) + 0.6), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(picks), columns, squeeze=False)
    for row, index in enumerate(picks):
        panels = [("input", dataset.images[index].permute(1, 2, 0).numpy(), {}),
                  ("riferimento", dataset.references[index].permute(1, 2, 0).numpy(), {})]
        panels += [(name, maps[index], dict(cmap="magma", vmin=0, vmax=1)) for name, maps in normalized.items()]
        panels += [("maschera vera", masks[index] > 0, dict(cmap="gray", vmin=0, vmax=1))]
        for column, (name, picture, style) in enumerate(panels):
            axis = axes[row, column]
            axis.imshow(picture, **style)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(name, fontsize=9)
            if column == 0:
                axis.set_ylabel(f"{dataset.categories[index]}\n{dataset.names[index]}", fontsize=7)
    if title:
        figure.suptitle(title, fontsize=10)
    figure.savefig(path, dpi=110)
    return path


def compare_figure(run_dirs, obj, seed=0, out=None, eval_dir=None, per_category=2):
    """Figura con SplatPose e le mappe salvate (save_maps) di più esecuzioni sulle stesse immagini."""
    dataset = MadSimTest(Path(eval_dir) if eval_dir else find_evaluation_dir(obj, seed))
    methods = {"SplatPose": dataset.splatpose_maps()}
    for run_dir in run_dirs:
        saved = np.load(maps_path(run_dir, obj, seed))
        if list(saved["names"]) != dataset.names:
            raise ValueError(f"Le mappe di {run_dir} non corrispondono alle immagini di {dataset.root}")
        config = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
        methods[f"{config['mode']} ({config['image_source']})"] = saved["maps"].astype(np.float32)
    out = Path(out) if out else Path(run_dirs[0]).parent / f"compare_{obj}_seed{seed}.png"
    return qualitative_figure(dataset, methods, dataset.masks(), out,
                              picks=pick_examples(dataset, per_category), title=obj)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valuta una testa sul test set di MAD-Sim, accanto a SplatPose.")
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument("-c", "--objects", nargs="+", default=None)
    parser.add_argument("-seed", type=int, default=0, help="seed della baseline di SplatPose da cui leggere il test")
    parser.add_argument("--sigma", type=float, default=SPLATPOSE_SIGMA)
    parser.add_argument("--save_maps", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--compare", nargs="+", type=Path, default=None,
                        help="esecuzioni da mettere a confronto in una figura (servono le mappe salvate)")
    args = parser.parse_args()
    if args.compare:
        for name in args.objects or []:
            print(compare_figure(args.compare, name, args.seed))
    elif args.run_dir is None:
        parser.error("indica la cartella dell'esecuzione oppure --compare")
    else:
        evaluate_run(args.run_dir, args.objects, args.seed, args.sigma, args.device, args.save_maps, force=args.force)
