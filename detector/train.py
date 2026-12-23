"""Addestramento di una testa (single, two o diff) sui soli difetti sintetici.

La validazione usa solo il sintetico (le varianti messe da parte in manifest.csv): il test set di MAD-Sim
non entra mai nella scelta dell'epoca o degli iperparametri, come prescrive la consegna. La validazione usa lo
stesso disallineamento del riferimento dell'addestramento, ma fisso per ogni immagine, così misura anche la
robustezza agli errori di posa.

Loss: cross-entropy binaria per pixel (lezione 8) con pos_weight, perché i pixel di difetto sono pochissimi,
più la Dice loss sul batch (bce_dice), che bilancia ulteriormente le due classi. L'epoca migliore è quella con
la average precision sui pixel di validazione più alta (select_metric).

Un'epoca è un numero fisso di passi (steps_per_epoch), non un giro completo dei dati: così chi si allena con
pochi difetti fa tanti aggiornamenti quanti chi ne ha molti, e la curva "quanti difetti servono" misura i dati e
non la durata dell'addestramento. Per lo stesso motivo le viste sane sono sempre tutte disponibili, e neg_ratio
decide solo quanto spesso vengono estratte.

Ogni esecuzione scrive in una cartella:
    config.json   la configurazione completa
    log.csv       loss e metriche di validazione per epoca
    best.pt       la testa dell'epoca migliore (con la configurazione)
    last.pt       la testa dell'ultima epoca
    done.json     scritto per ultimo: se esiste, l'addestramento è completo e una nuova chiamata lo salta, ma solo
                  se configurazione e difetti sono gli stessi; altrimenti si ferma con un errore

Esempio:
    python -m detector.train -c 02Unicorn --mode two
    python -m detector.train -c 02Unicorn --mode single --image_source render --run_dir MAD-Sim_3dgs/detector_runs/prova
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .backbone import WEIGHTS, FrozenEfficientNet
from .data import (OBJECTS, SYNTHETIC_ROOT, DATA_ROOT, Augmentation, SyntheticPairs, load_manifest, seed_worker,
                   summarize_manifest)
from .heads import DefectHead, count_parameters
from .inference import forward, pick_device, predict, save_checkpoint
from .metrics import validation_metrics

RUNS_ROOT = DATA_ROOT / "detector_runs"
# Campi che cambiano da un computer all'altro ma non il risultato: non contano nel confronto fra configurazioni.
MACHINE_FIELDS = ("synthetic_root", "backbone_weights", "num_workers")


@dataclass
class TrainConfig:
    """Tutto ciò che definisce un addestramento; finisce in config.json e nel checkpoint."""
    objects: list = field(default_factory=lambda: list(OBJECTS))
    synthetic_root: str = str(SYNTHETIC_ROOT)
    mode: str = "two"
    image_source: str = "composite"
    reference_column: str = "clean_render"
    categories: list = None            # None = tutti i tipi di difetto
    max_defects: int = None            # numero di difetti diversi, con tutte le loro viste (None = tutti)
    max_positives: int = None          # numero di immagini difettose (None = tutte); lo legge evaluate.py
    neg_ratio: float = 0.5
    val_fraction: float = 0.2
    split_seed: int = 0
    augmentation: dict = field(default_factory=lambda: asdict(Augmentation()))
    epochs: int = 30
    steps_per_epoch: int = 50
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    loss: str = "bce_dice"
    pos_weight: float = 10.0
    patience: int = 10
    select_metric: str = "pixel_ap"
    width: int = 64
    hidden: int = 128
    dropout: float = 0.1
    seed: int = 0
    num_workers: int = 2
    backbone_weights: str = WEIGHTS
    pretrained_backbone: bool = True

    @classmethod
    def from_dict(cls, values):
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in values.items() if k in known})


def default_run_name(config):
    objects = "+".join(config.objects)
    return f"{config.mode}_{config.image_source}_{objects}_seed{config.seed}"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def segmentation_loss(logits, target, kind="bce_dice", pos_weight=10.0):
    """Cross-entropy binaria per pixel con pos_weight, più (bce_dice) la Dice loss calcolata sull'intero batch."""
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=logits.new_tensor(pos_weight))
    if kind == "bce":
        return bce
    if kind != "bce_dice":
        raise ValueError(f"loss sconosciuta: {kind}")
    probabilities = torch.sigmoid(logits)
    # Sul batch intero: anche un batch di soli esempi sani spinge le probabilità verso zero.
    dice = 1 - (2 * (probabilities * target).sum() + 1) / (probabilities.sum() + target.sum() + 1)
    return bce + dice


def load_rows(config):
    rows = []
    for obj in config.objects:
        rows += load_manifest(Path(config.synthetic_root) / obj, val_fraction=config.val_fraction,
                              seed=config.split_seed)
    return rows


def select_defects(rows, max_defects, seed=0, categories=None):
    """Tiene max_defects difetti diversi, con tutte le loro viste, e tutte le righe good.

    Si contano i difetti e non le immagini, perché cinque viste dello stesso difetto sono quasi la stessa
    informazione. I difetti si prendono a turno da ogni coppia (oggetto, tipo), così i tipi restano bilanciati.
    A parità di seed gli insiemi sono annidati: quello da 10 è contenuto in quello da 20.
    """
    groups = {}
    for row in rows:
        if row["category"] != "good" and (categories is None or row["category"] in categories):
            groups.setdefault((row["object"], row["category"]), set()).add(row["variant"])
    rng = random.Random(seed)
    queues = {}
    for key in sorted(groups):
        queues[key] = sorted(groups[key])
        rng.shuffle(queues[key])
    available = sum(len(queue) for queue in queues.values())
    if not 0 < max_defects <= available:
        raise ValueError(f"max_defects = {max_defects}, ma i difetti di addestramento sono {available}")
    chosen = set()
    for turn in range(max(len(queue) for queue in queues.values())):
        for key, queue in queues.items():
            if turn < len(queue) and len(chosen) < max_defects:
                chosen.add((*key, queue[turn]))
    return [r for r in rows if r["category"] == "good" or (r["object"], r["category"], r["variant"]) in chosen]


def check_split(rows):
    """Si ferma se uno stesso difetto sta sia in addestramento sia in validazione."""
    splits = {}
    for row in rows:
        if row["category"] != "good":
            splits.setdefault((row["object"], row["category"], row["variant"]), set()).add(row["split"])
    shared = sorted(key for key, values in splits.items() if len(values) > 1)
    if shared:
        raise ValueError(f"{len(shared)} difetti sia in train sia in val, per esempio {shared[0]}")


def rows_fingerprint(rows):
    """Impronta dell'elenco dei dati: cambia se cambiano i difetti, le viste o la divisione train/val."""
    keys = sorted("|".join(str(row[k]) for k in ("object", "category", "variant", "view", "split")) for row in rows)
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()[:16]


def check_same_run(run_dir, config, fingerprint):
    """Si ferma se l'esecuzione già completa in run_dir usava un'altra configurazione o altri difetti."""
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    current = json.loads(json.dumps(asdict(config)))
    changed = sorted(key for key in set(saved) | set(current)
                     if key not in MACHINE_FIELDS and saved.get(key) != current.get(key))
    if json.loads((run_dir / "done.json").read_text(encoding="utf-8")).get("data_fingerprint") != fingerprint:
        changed.append("dati sintetici")
    if changed:
        raise RuntimeError(f"{run_dir} contiene un addestramento diverso (cambiano: {', '.join(changed)}). "
                           "Rinomina quella cartella oppure scegline un'altra.")


def build_datasets(config, rows):
    """Dataset di addestramento e di validazione (None se fra le varianti di validazione non ci sono difetti)."""
    augmentation = Augmentation(**config.augmentation)
    common = dict(image_source=config.image_source, reference_column=config.reference_column,
                  categories=config.categories, need_reference=config.mode != "single")
    train_rows = [r for r in rows if r["split"] == "train"]
    if config.max_defects is not None:
        train_rows = select_defects(train_rows, config.max_defects, config.seed, config.categories)
    # Nel dataset entrano tutte le viste sane, una volta ciascuna; quanto spesso escono lo decide make_sampler.
    n_good = sum(r["category"] == "good" for r in train_rows)
    n_defective = sum(r["category"] != "good" and (config.categories is None or r["category"] in config.categories)
                      for r in train_rows)
    if config.max_positives is not None:
        n_defective = min(n_defective, config.max_positives)
    if config.neg_ratio > 0 and not n_good:
        raise ValueError("neg_ratio > 0 ma non ci sono viste sane di addestramento")
    train_ratio = n_good / n_defective if config.neg_ratio > 0 and n_defective else 0.0
    train_set = SyntheticPairs(train_rows, max_positives=config.max_positives, neg_ratio=train_ratio,
                               augmentation=augmentation, seed=config.seed, **common)
    # In validazione niente flip e zoom, ma lo stesso disallineamento del riferimento, fisso per immagine.
    val_augmentation = Augmentation(**{**config.augmentation, "flip": False, "zoom": (1.0, 1.0)})
    try:
        val_set = SyntheticPairs([r for r in rows if r["split"] == "val"], augmentation=val_augmentation,
                                 neg_ratio=config.neg_ratio, deterministic=True, seed=config.split_seed, **common)
    except ValueError as error:
        print(f"attenzione: niente validazione ({error}); si tiene l'ultima epoca")
        val_set = None
    return train_set, val_set


def sample_weights(n_positives, n_negatives, neg_ratio):
    """Pesi di estrazione: in media neg_ratio immagini sane per ogni immagine difettosa."""
    return [1 / n_positives] * n_positives + ([neg_ratio / n_negatives] * n_negatives if n_negatives else [])


def make_sampler(train_set, config, generator):
    """Estrae a caso steps_per_epoch batch per epoca, qualunque sia il numero di immagini."""
    weights = sample_weights(len(train_set.positives), train_set.n_negatives, config.neg_ratio)
    return WeightedRandomSampler(weights, config.steps_per_epoch * config.batch_size, replacement=True,
                                 generator=generator)


def train(config, run_dir=None, device=None, verbose=True):
    """Addestra una testa e restituisce la cartella dell'esecuzione. Se l'esecuzione è già completa, la salta."""
    if isinstance(config, dict):
        config = TrainConfig.from_dict(config)
    run_dir = Path(run_dir) if run_dir is not None else RUNS_ROOT / default_run_name(config)
    rows = load_rows(config)
    check_split(rows)
    fingerprint = rows_fingerprint(rows)
    if (run_dir / "done.json").is_file():
        check_same_run(run_dir, config, fingerprint)
        if verbose:
            print(f"[già fatto] {run_dir}")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    seed_everything(config.seed)
    device = pick_device(device)

    train_set, val_set = build_datasets(config, rows)
    if verbose:
        print(f"Addestramento {run_dir.name} su {device}: {len(train_set.positives)} immagini difettose e "
              f"{train_set.n_negatives} sane, {config.steps_per_epoch} passi per epoca; validazione: "
              f"{0 if val_set is None else len(val_set)} immagini")
        for (obj, category, split), count in sorted(summarize_manifest(rows).items()):
            if config.categories is None or category in config.categories or category == "good":
                print(f"    {obj} {category:8s} {split:5s} {count}")

    generator = torch.Generator().manual_seed(config.seed)
    loader_args = dict(batch_size=config.batch_size, num_workers=config.num_workers, worker_init_fn=seed_worker,
                       pin_memory=device.type == "cuda", persistent_workers=config.num_workers > 0)
    train_loader = DataLoader(train_set, sampler=make_sampler(train_set, config, generator), generator=generator,
                              **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args) if val_set is not None else None

    backbone = FrozenEfficientNet(config.backbone_weights, pretrained=config.pretrained_backbone).to(device)
    head = DefectHead(config.mode, width=config.width, hidden=config.hidden, dropout=config.dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    if verbose:
        print(f"Testa {config.mode}: {count_parameters(head):,} parametri addestrabili")

    log_path = run_dir / "log.csv"
    log_fields = ["epoch", "lr", "train_loss", "val_loss", "pixel_ap", "pixel_auroc", "image_auroc", "seconds"]
    with open(log_path, "w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=log_fields).writeheader()

    best_value, best_epoch, best_metrics, waited = -np.inf, None, {}, 0
    start = time.time()
    for epoch in range(1, config.epochs + 1):
        epoch_start = time.time()
        head.train()
        losses = []
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            references = batch["reference"].to(device, non_blocking=True) if head.needs_reference else None
            target = batch["mask"].to(device, non_blocking=True)
            loss = segmentation_loss(forward(backbone, head, images, references), target, config.loss,
                                     config.pos_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        metrics, val_loss = {}, float("nan")
        if val_loader is not None:
            probabilities, masks = predict(backbone, head, val_loader, device, return_masks=True)
            # Un pixel ogni due per lato: basta per confrontare le epoche e costa un quarto.
            metrics = validation_metrics(probabilities[:, ::2, ::2], masks[:, ::2, ::2])
            logits = torch.logit(torch.from_numpy(probabilities).clamp(1e-6, 1 - 1e-6)).unsqueeze(1)
            val_loss = segmentation_loss(logits, torch.from_numpy(masks).float().unsqueeze(1), config.loss,
                                         config.pos_weight).item()
        row = {"epoch": epoch, "lr": lr, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
               **{k: metrics.get(k, float("nan")) for k in ("pixel_ap", "pixel_auroc", "image_auroc")},
               "seconds": time.time() - epoch_start}
        with open(log_path, "a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=log_fields).writerow(row)
        if verbose:
            print(f"  epoca {epoch:3d}  loss {row['train_loss']:.4f}  val loss {val_loss:.4f}  "
                  f"val pixel AP {row['pixel_ap']:.4f}  val image AUROC {row['image_auroc']:.4f}  "
                  f"({row['seconds']:.0f} s)", flush=True)

        save_checkpoint(run_dir / "last.pt", head, asdict(config), epoch, metrics)
        value = metrics.get(config.select_metric, -np.inf) if val_loader is not None else epoch
        if best_epoch is None or value > best_value:
            best_value, best_epoch, best_metrics, waited = value, epoch, metrics, 0
            save_checkpoint(run_dir / "best.pt", head, asdict(config), epoch, metrics)
        else:
            waited += 1
            if waited >= config.patience:
                if verbose:
                    print(f"  arresto anticipato: {config.select_metric} non migliora da {waited} epoche")
                break

    summary = {"status": "complete", "best_epoch": best_epoch, "best_val_metrics": best_metrics,
               "epochs_run": epoch, "train_positives": len(train_set.positives),
               "train_defects": len({(r["object"], r["category"], r["variant"]) for r in train_set.positives}),
               "train_good_views": train_set.n_negatives, "data_fingerprint": fingerprint,
               "val_images": 0 if val_set is None else len(val_set),
               "trainable_parameters": count_parameters(head), "seconds": time.time() - start, "device": str(device)}
    # done.json è scritto per ultimo: un addestramento interrotto non risulta completo.
    (run_dir / "done.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if verbose:
        print(f"Fatto: epoca migliore {best_epoch}, {config.select_metric} = {best_value:.4f}. Cartella: {run_dir}")
    return run_dir


def add_config_arguments(parser):
    """Argomenti da riga di comando che corrispondono ai campi principali di TrainConfig."""
    defaults = TrainConfig()
    parser.add_argument("-c", "--objects", nargs="+", default=defaults.objects, help="oggetti su cui addestrare")
    parser.add_argument("--synthetic_root", default=defaults.synthetic_root)
    parser.add_argument("--mode", choices=("single", "two", "diff"), default=defaults.mode)
    parser.add_argument("--image_source", choices=("render", "composite"), default=defaults.image_source)
    parser.add_argument("--reference_column", default=defaults.reference_column)
    parser.add_argument("--categories", nargs="+", default=None, help="tipi di difetto (default: tutti)")
    parser.add_argument("--max_defects", type=int, default=None, help="numero di difetti diversi (default: tutti)")
    parser.add_argument("--neg_ratio", type=float, default=defaults.neg_ratio)
    parser.add_argument("--jitter_prob", type=float, default=Augmentation().jitter_prob)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--steps_per_epoch", type=int, default=defaults.steps_per_epoch)
    parser.add_argument("--batch_size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--loss", choices=("bce", "bce_dice"), default=defaults.loss)
    parser.add_argument("--pos_weight", type=float, default=defaults.pos_weight)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--num_workers", type=int, default=defaults.num_workers)


def config_from_args(args):
    augmentation = asdict(Augmentation())
    augmentation["jitter_prob"] = args.jitter_prob
    return TrainConfig(objects=args.objects, synthetic_root=args.synthetic_root, mode=args.mode,
                       image_source=args.image_source, reference_column=args.reference_column,
                       categories=args.categories, max_defects=args.max_defects, neg_ratio=args.neg_ratio,
                       augmentation=augmentation, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
                       batch_size=args.batch_size, lr=args.lr,
                       loss=args.loss, pos_weight=args.pos_weight, seed=args.seed, num_workers=args.num_workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Addestra una testa sui difetti sintetici.")
    add_config_arguments(parser)
    parser.add_argument("--run_dir", type=Path, default=None, help="cartella dell'esecuzione (default: automatica)")
    parser.add_argument("--device", default=None)
    arguments = parser.parse_args()
    train(config_from_args(arguments), arguments.run_dir, arguments.device)
