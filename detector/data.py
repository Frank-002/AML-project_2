"""Dati della parte 3: difetti sintetici per l'addestramento, test set di MAD-Sim per la valutazione.

Test set (MadSimTest)
---------------------
Non si riesegue SplatPose. Ogni valutazione di train_and_render.py esporta, per ogni immagine di test, la
cartella images/<NNNN>_<tipo>_<nome>/ con input.png (800x800), reference.png (il rendering alla posa stimata),
mask.png e anomaly_map.npy (224x224), più scores.csv con tipo ed etichetta. Sono esattamente i dati che la
consegna chiede di usare: le immagini reali, i riferimenti stimati da SplatPose e le mappe con cui confrontarsi.
La cartella è quella indicata in results/baseline_results.csv (scritto da run_baseline.py).

Dataset sintetico (scan_synthetic, SyntheticPairs)
--------------------------------------------------
Il formato è quello scritto da splat_editing/generate.py in MAD-Sim_3dgs/synthetic_finer/<oggetto>/:
    train/good/view_<NNN>.png                  rendering sano dello splat fine, vista di training NNN
    test/<Tipo>/<variante>_view_<NNN>.png      rendering con il difetto
    ground_truth/<Tipo>/<variante>_view_<NNN>_mask.png
scan_synthetic lo traduce in un manifest (manifest.csv nella stessa cartella), una riga per immagine, con i
percorsi relativi alla cartella dell'oggetto. Se la parte 2 produce altri file (per esempio riferimenti resi
con lo splat della baseline, vedi render_references.py) basta aggiungere una colonna al manifest.
Per ogni vista c'è anche una riga "good" senza difetto: diventa un esempio negativo con maschera vuota.

Da dove vengono immagine e riferimento (le scelte che decidono il trasferimento al test set reale)
---------------------------------------------------------------------------------------------------
Al test l'immagine è un rendering Blender di MAD-Sim e il riferimento è lo splat della baseline a una posa
stimata, con piccoli errori: immagine e riferimento differiscono in molti punti anche senza difetti. Nel
sintetico di generate.py, invece, immagine difettosa e riferimento vengono dallo stesso splat e dalla stessa
posa esatta: differiscono solo nel difetto. Una testa two-stream addestrata così impara "ogni differenza è un
difetto", cioè la regola di SplatPose. Per questo:

- image_source="composite": l'immagine ispezionata è la vera immagine di training (Blender) della stessa vista,
  con il difetto incollato dove dice la maschera (bordo sfumato di 1 px). Fuori dal difetto il dominio è quello
  del test; il riferimento resta il rendering dello splat, quindi le differenze innocue fra immagine reale e
  splat ci sono già. Si usano solo immagini di training: il test set resta intatto.
  image_source="render" usa il rendering difettoso così com'è (il sintetico "ingenuo", utile come confronto).
- esempi negativi (neg_ratio): coppie senza difetto e maschera vuota, perché la testa impari che le
  differenze di ricostruzione e di posa non sono difetti;
- disallineamento del riferimento (Augmentation.jitter_*): piccole traslazioni, rotazioni, sfocature e
  variazioni di luminosità applicate solo al riferimento, che imitano gli errori residui della posa di SplatPose.
  La maschera resta allineata all'immagine ispezionata, come al test.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from project_paths import project_path
from .backbone import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE

OBJECTS = ("02Unicorn", "03Mallard", "07Owl", "16Cat")
CATEGORIES = ("Stains", "Burrs", "Missing")
DATA_ROOT = Path(project_path("MAD-Sim_3dgs"))
SYNTHETIC_ROOT = DATA_ROOT / "synthetic_finer"
BASELINE_CSV = Path(project_path("results", "baseline_results.csv"))
MANIFEST = "manifest.csv"
MANIFEST_COLUMNS = ("object", "category", "variant", "view", "split", "image", "mask", "clean_render",
                    "real_image", "baseline_render")
# generate.py chiama i campioni <variante>_view_<vista>, con la vista su tre cifre (come check_masks.py).
VIEW_PATTERN = re.compile(r"^(?P<variant>.+)_view_(?P<view>\d{3})$")
WHITE = (255, 255, 255)


# ---------------------------------------------------------------------------
# Conversione delle immagini nel formato del backbone
# ---------------------------------------------------------------------------

def load_rgb(path):
    """Immagine RGB; un PNG con canale alfa viene composto su sfondo bianco, come nel training di 3DGS (-w)."""
    image = Image.open(path)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, WHITE + (255,))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def resize_uint8(image):
    """Resize(224) di torchvision su PIL, poi tensore uint8 [3, 224, 224]: gli stessi pixel che vede SplatPose."""
    return TF.pil_to_tensor(TF.resize(image, INPUT_SIZE))


def normalize_uint8(batch):
    """Da uint8 a float normalizzato con media e deviazione di ImageNet (equivale a ToTensor + Normalize)."""
    batch = batch.float() / 255
    mean = batch.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = batch.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return (batch - mean) / std


def resize_mask(mask):
    """Maschera binaria [224, 224] (uint8 0/1), ridimensionata con NEAREST come tf_mask in train_and_render.py."""
    resized = TF.resize(mask.convert("L"), INPUT_SIZE, interpolation=InterpolationMode.NEAREST)
    return torch.from_numpy((np.asarray(resized) > 127).astype(np.uint8))


# ---------------------------------------------------------------------------
# Test set di MAD-Sim: le valutazioni esportate da SplatPose
# ---------------------------------------------------------------------------

def find_evaluation_dir(obj, seed=0, csv_path=BASELINE_CSV):
    """Cartella evaluation_* ufficiale della baseline di SplatPose per un oggetto e un seed.

    È solo quella scritta in results/baseline_results.csv (colonna evaluation_dir, relativa alla radice del
    progetto). Se manca ci si ferma, senza ripiegare su un'altra valutazione: training e posa di SplatPose non
    sono deterministici, quindi una valutazione rifatta altrove (per esempio su Colab) dà numeri diversi, e il
    confronto con le teste userebbe il riferimento sbagliato senza che nessuno se ne accorga.
    """
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["class"] == obj and int(row["seed"]) == seed]
    if len(rows) != 1:
        raise ValueError(f"{csv_path}: attesa una riga per {obj}, seed {seed}, trovate {len(rows)}")
    evaluation_dir = Path(project_path(*rows[0]["evaluation_dir"].split("/")))
    if not (evaluation_dir / "summary.json").is_file():
        raise FileNotFoundError(
            f"Manca la valutazione ufficiale di SplatPose per {obj}, seed {seed}: {evaluation_dir}. "
            "Va copiata dal PC su cui è stata fatta la baseline, senza rinominarla.")
    return evaluation_dir


class MadSimTest(Dataset):
    """Immagini di test di MAD-Sim con i riferimenti, le maschere e le mappe di SplatPose.

    L'ordine è quello di scores.csv, cioè quello del test set. Con load_images=False si leggono solo maschere,
    etichette e mappe (basta per check_splatpose.py).
    """

    def __init__(self, evaluation_dir, load_images=True):
        self.root = Path(evaluation_dir)
        self.summary = json.loads((self.root / "summary.json").read_text(encoding="utf-8"))
        with open(self.root / "scores.csv", newline="", encoding="utf-8") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise ValueError(f"{self.root / 'scores.csv'} è vuoto")
        self.items = [self.root / row["artifacts_dir"] for row in self.rows]
        self.names = [item.name for item in self.items]
        self.categories = [row["category"] for row in self.rows]
        self.labels = np.array([int(row["dataset_class_id"]) for row in self.rows])
        self.images = self.references = None
        if load_images:
            # 300 immagini circa per oggetto: in uint8 a 224 px occupano meno di 100 MB.
            self.images = torch.stack([resize_uint8(load_rgb(item / "input.png")) for item in self.items])
            self.references = torch.stack([resize_uint8(load_rgb(item / "reference.png")) for item in self.items])

    def __len__(self):
        return len(self.items)

    def masks(self):
        """Maschere [N, 224, 224] uint8 0/1, le stesse usate per le metriche di SplatPose."""
        return np.stack([(np.asarray(Image.open(item / "mask.png").convert("L")) > 0).astype(np.uint8)
                         for item in self.items])

    def splatpose_maps(self):
        """Mappe di SplatPose [N, 224, 224], già smussate e normalizzate come nelle sue metriche."""
        return np.stack([np.load(item / "anomaly_map.npy") for item in self.items])

    def __getitem__(self, index):
        if self.images is None:
            raise RuntimeError("Dataset creato con load_images=False")
        return {"image": normalize_uint8(self.images[index]), "reference": normalize_uint8(self.references[index]),
                "index": index}


# ---------------------------------------------------------------------------
# Dataset sintetico: manifest
# ---------------------------------------------------------------------------

def real_image_paths(data_dir):
    """Per ogni vista di training, il percorso della vera immagine (MAD-Sim_3dgs/<oggetto>/transforms_train.json).

    È la stessa regola di readCamerasFromTransforms: file_path della vista più l'estensione .png.
    """
    transforms_file = Path(data_dir) / "transforms_train.json"
    if not transforms_file.is_file():
        return {}
    frames = json.loads(transforms_file.read_text(encoding="utf-8"))["frames"]
    paths = {}
    for view, frame in enumerate(frames):
        path = Path(data_dir) / (frame["file_path"] + ("" if frame["file_path"].endswith(".png") else ".png"))
        if path.is_file():
            paths[view] = path
    return paths


def scan_synthetic(object_dir, data_dir=None):
    """Righe del manifest per una cartella nel formato di generate.py (senza la colonna split).

    object_dir: per esempio MAD-Sim_3dgs/synthetic_finer/02Unicorn.
    data_dir: dati 3DGS dell'oggetto (MAD-Sim_3dgs/<oggetto>), per trovare le immagini di training reali.
    I percorsi sono relativi a object_dir, con "/" come separatore: il manifest vale su Windows, Linux e Colab.
    """
    object_dir = Path(object_dir)
    obj = object_dir.name
    data_dir = DATA_ROOT / obj if data_dir is None else Path(data_dir)
    relative = lambda path: Path(path).relative_to(object_dir).as_posix()

    clean = {}
    for path in sorted((object_dir / "train" / "good").glob("view_*.png")):
        clean[int(path.stem.split("_")[1])] = path
    if not clean:
        raise FileNotFoundError(f"Nessun rendering sano in {object_dir / 'train' / 'good'}")
    real = real_image_paths(data_dir)
    baseline = {int(p.stem.split("_")[1]): p for p in sorted((object_dir / "reference_baseline").glob("view_*.png"))
                if re.fullmatch(r"view_\d{3}", p.stem)}

    def common(view):
        # Percorso della vera immagine: relativo a object_dir se possibile, altrimenti assoluto.
        real_path = ""
        if view in real:
            try:
                real_path = os.path.relpath(real[view], object_dir).replace(os.sep, "/")
            except ValueError:  # Windows, dischi diversi: nessun percorso relativo possibile
                real_path = str(real[view])
        perturbed = sorted((object_dir / "reference_baseline").glob(f"view_{view:03d}_p*.png"))
        baseline_paths = ([relative(baseline[view])] if view in baseline else []) + [relative(p) for p in perturbed]
        return {"object": obj, "view": view, "clean_render": relative(clean[view]), "real_image": real_path,
                "baseline_render": ";".join(baseline_paths)}

    rows = []
    for image in sorted((object_dir / "test").glob("*/*.png")):
        match = VIEW_PATTERN.match(image.stem)
        if match is None:
            continue
        category, view = image.parent.name, int(match["view"])
        mask = object_dir / "ground_truth" / category / f"{image.stem}_mask.png"
        if not mask.is_file() or view not in clean:
            print(f"attenzione: {image} senza maschera o senza rendering sano della vista {view}, ignorata")
            continue
        rows.append({**common(view), "category": category, "variant": match["variant"],
                     "image": relative(image), "mask": relative(mask)})
    for view in sorted(clean):
        rows.append({**common(view), "category": "good", "variant": f"good_{view:03d}",
                     "image": relative(clean[view]), "mask": ""})
    return rows


def assign_splits(rows, val_fraction=0.2, seed=0):
    """Divide le righe in train e val per variante, così tutte le viste di uno stesso difetto stanno insieme.

    Le viste di un difetto sono quasi duplicati: dividerle fra train e val gonfierebbe la validazione. La
    divisione è stratificata per tipo; un tipo con una sola variante resta tutto in train. Le righe good si
    dividono per vista.
    """
    rng = random.Random(seed)
    groups = {}
    for row in rows:
        groups.setdefault(row["category"], {}).setdefault(row["variant"], []).append(row)
    for category in sorted(groups):
        variants = sorted(groups[category])
        rng.shuffle(variants)
        n_val = 0
        if len(variants) > 1 and val_fraction > 0:
            n_val = min(max(1, round(val_fraction * len(variants))), len(variants) - 1)
        val = set(variants[:n_val])
        for variant, members in groups[category].items():
            for row in members:
                row["split"] = "val" if variant in val else "train"
    return rows


def write_manifest(object_dir, rows):
    path = Path(object_dir) / MANIFEST
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in MANIFEST_COLUMNS})
    return path


def load_manifest(object_dir, rebuild=False, val_fraction=0.2, seed=0, data_dir=None):
    """Righe del manifest di un oggetto; lo crea se manca (o se rebuild=True). I percorsi diventano assoluti."""
    object_dir = Path(object_dir)
    path = object_dir / MANIFEST
    if rebuild or not path.is_file():
        write_manifest(object_dir, assign_splits(scan_synthetic(object_dir, data_dir), val_fraction, seed))
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["view"] = int(row["view"])
        row["root"] = str(object_dir)
    return rows


def summarize_manifest(rows):
    """Conteggi per tipo e split, per controllare il manifest a colpo d'occhio."""
    counts = {}
    for row in rows:
        key = (row["object"], row["category"], row["split"])
        counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Dataset sintetico: coppie (immagine, riferimento, maschera) con augmentation
# ---------------------------------------------------------------------------

@dataclass
class Augmentation:
    """Augmentation; le ampiezze in pixel e la sfocatura sono riferite alla risoluzione di 224 px.

    Congiunte (immagine, riferimento e maschera insieme): flip orizzontale e zoom attorno al centro. Lo zoom
    imita le camere del test set, che non sono alla distanza di quelle di training (vedi calibrate.py).
    Solo sul riferimento, con probabilità jitter_prob: traslazione, rotazione, scala, sfocatura, luminosità e
    contrasto. Imitano gli errori residui della posa e della ricostruzione. Con jitter_prob=0 il riferimento
    è perfettamente allineato.
    """
    flip: bool = True
    zoom: tuple = (0.85, 1.2)
    jitter_prob: float = 0.8
    jitter_shift: float = 3.0
    jitter_rotate: float = 1.5
    jitter_scale: float = 0.02
    jitter_blur: float = 0.8
    jitter_color: float = 0.05

    @classmethod
    def none(cls):
        return cls(flip=False, zoom=(1.0, 1.0), jitter_prob=0.0)


def _affine(image, rng, angle, shift, scale, fill, nearest=False):
    interpolation = InterpolationMode.NEAREST if nearest else InterpolationMode.BILINEAR
    return TF.affine(image, angle=angle, translate=list(shift), scale=scale, shear=[0.0, 0.0],
                     interpolation=interpolation, fill=fill)


def jitter_reference(reference, aug, rng):
    """Disallinea e degrada leggermente il riferimento (vedi Augmentation)."""
    factor = reference.size[0] / INPUT_SIZE
    shift = (round(rng.uniform(-aug.jitter_shift, aug.jitter_shift) * factor),
             round(rng.uniform(-aug.jitter_shift, aug.jitter_shift) * factor))
    reference = _affine(reference, rng, rng.uniform(-aug.jitter_rotate, aug.jitter_rotate), shift,
                        1 + rng.uniform(-aug.jitter_scale, aug.jitter_scale), WHITE)
    sigma = rng.uniform(0, aug.jitter_blur) * factor
    if sigma > 0.05:
        reference = reference.filter(ImageFilter.GaussianBlur(radius=sigma))
    if aug.jitter_color > 0:
        reference = ImageEnhance.Brightness(reference).enhance(1 + rng.uniform(-aug.jitter_color, aug.jitter_color))
        reference = ImageEnhance.Contrast(reference).enhance(1 + rng.uniform(-aug.jitter_color, aug.jitter_color))
    return reference


class SyntheticPairs(Dataset):
    """Coppie (immagine ispezionata, riferimento, maschera) dal dataset sintetico.

    rows: righe di load_manifest (anche di più oggetti), già filtrate per split.
    image_source: "render" o "composite" (vedi la docstring del modulo).
    reference_column: colonna del manifest da cui prendere il riferimento ("clean_render" o "baseline_render";
        se la cella contiene più percorsi separati da ";" se ne sceglie uno a caso).
    categories: tipi di difetto da usare (None = tutti); max_positives: numero massimo di immagini difettose,
        scelte a caso con `seed` (per la curva "quante immagini servono").
    neg_ratio: numero di esempi senza difetto per ogni esempio difettoso; le viste sane vengono riusate, ogni
        volta con un'augmentation diversa.
    deterministic: stessa augmentation per lo stesso indice a ogni epoca (per la validazione).
    """

    def __init__(self, rows, image_source="composite", reference_column="clean_render", categories=None,
                 max_positives=None, neg_ratio=0.5, augmentation=None, need_reference=True, deterministic=False,
                 seed=0):
        if image_source not in ("render", "composite"):
            raise ValueError("image_source deve essere 'render' o 'composite'")
        self.image_source = image_source
        self.reference_column = reference_column
        self.augmentation = Augmentation() if augmentation is None else augmentation
        self.need_reference = need_reference
        self.deterministic = deterministic
        self.seed = seed
        wanted = set(CATEGORIES if categories is None else categories)
        positives = [r for r in rows if r["category"] != "good" and r["category"] in wanted]
        negatives = [r for r in rows if r["category"] == "good"]
        if max_positives is not None and max_positives < len(positives):
            positives = random.Random(seed).sample(positives, max_positives)
        if not positives:
            raise ValueError(f"Nessuna immagine difettosa dei tipi {sorted(wanted)} nelle righe date")
        if image_source == "composite":
            missing = [r for r in positives + negatives if not r["real_image"]]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} righe senza immagine di training reale (colonna real_image), per esempio "
                    f"{missing[0]['object']} vista {missing[0]['view']}: servono i dati MAD-Sim_3dgs/<oggetto> "
                    "oppure image_source='render'.")
        if need_reference:
            empty = [r for r in positives + negatives if not r[reference_column]]
            if empty:
                raise ValueError(f"{len(empty)} righe senza riferimento nella colonna {reference_column}")
        self.positives = positives
        self.negatives = negatives
        self.n_negatives = int(round(neg_ratio * len(positives))) if negatives else 0

    def __len__(self):
        return len(self.positives) + self.n_negatives

    def row(self, index):
        if index < len(self.positives):
            return self.positives[index]
        return self.negatives[(index - len(self.positives)) % len(self.negatives)]

    @staticmethod
    def _path(row, column, rng):
        options = [p for p in row[column].split(";") if p]
        path = Path(rng.choice(options))
        return path if path.is_absolute() else Path(row["root"]) / path

    def _inspected(self, row, rng):
        """Immagine ispezionata alla risoluzione nativa e maschera (PIL), secondo image_source."""
        with Image.open(self._path(row, "clean_render", rng)) as clean:
            size = clean.size  # legge solo l'intestazione del file
        if row["category"] == "good":
            source = "real_image" if self.image_source == "composite" else "image"
            image = load_rgb(self._path(row, source, rng))
            return image.resize(size, Image.BILINEAR) if image.size != size else image, Image.new("L", size, 0)
        defect = load_rgb(self._path(row, "image", rng))
        mask = Image.open(self._path(row, "mask", rng)).convert("L")
        if self.image_source == "render":
            return defect, mask
        real = load_rgb(self._path(row, "real_image", rng))
        if real.size != defect.size:
            real = real.resize(defect.size, Image.BILINEAR)
        # Il difetto viene dal rendering, il resto dall'immagine reale; il bordo sfumato evita una cucitura netta.
        alpha = mask.point(lambda v: 255 if v > 127 else 0).filter(ImageFilter.GaussianBlur(radius=1))
        return Image.composite(defect, real, alpha), mask

    def __getitem__(self, index):
        rng = random.Random(self.seed * 1_000_003 + index) if self.deterministic else random
        row = self.row(index)
        image, mask = self._inspected(row, rng)
        reference = None
        if self.need_reference:
            reference = load_rgb(self._path(row, self.reference_column, rng))
            if reference.size != image.size:
                reference = reference.resize(image.size, Image.BILINEAR)

        aug = self.augmentation
        if aug.flip and rng.random() < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
            reference = TF.hflip(reference) if reference is not None else None
        low, high = aug.zoom
        if high > low or low != 1.0:
            # Zoom uniforme in scala logaritmica, uguale per immagine, riferimento e maschera.
            scale = math.exp(rng.uniform(math.log(low), math.log(high)))
            image = _affine(image, rng, 0.0, (0, 0), scale, WHITE)
            mask = _affine(mask, rng, 0.0, (0, 0), scale, 0, nearest=True)
            reference = _affine(reference, rng, 0.0, (0, 0), scale, WHITE) if reference is not None else None
        if reference is not None and aug.jitter_prob > 0 and rng.random() < aug.jitter_prob:
            reference = jitter_reference(reference, aug, rng)

        item = {"image": normalize_uint8(resize_uint8(image)),
                "mask": resize_mask(mask).float().unsqueeze(0),
                "is_good": row["category"] == "good"}
        if reference is not None:
            item["reference"] = normalize_uint8(resize_uint8(reference))
        return item


def preview(dataset, path, count=8, seed=0):
    """Figura con alcuni campioni del dataset: immagine ispezionata, riferimento, |differenza|, maschera.

    Serve a controllare a occhio che cosa vede la testa (composizione, disallineamento, maschere).
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from .backbone import denormalize

    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(dataset)), min(count, len(dataset))))
    figure = Figure(figsize=(8.8, 2.2 * len(indices)), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(indices), 4, squeeze=False)
    for row, index in enumerate(indices):
        item = dataset[index]
        image = denormalize(item["image"])
        reference = denormalize(item["reference"]) if "reference" in item else torch.zeros_like(image)
        panels = [("immagine", image.permute(1, 2, 0).numpy(), {}),
                  ("riferimento", reference.permute(1, 2, 0).numpy(), {}),
                  ("|differenza|", (image - reference).abs().sum(0).numpy(), dict(cmap="magma", vmin=0, vmax=1.5)),
                  ("maschera", item["mask"][0].numpy(), dict(cmap="gray", vmin=0, vmax=1))]
        for column, (title, picture, style) in enumerate(panels):
            axes[row, column].imshow(picture, **style)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            if row == 0:
                axes[row, column].set_title(title, fontsize=9)
        axes[row, 0].set_ylabel(dataset.row(index)["category"], fontsize=8)
    figure.savefig(path, dpi=100)
    return path


def seed_worker(worker_id):
    """Semi diversi e riproducibili per i worker del DataLoader (random, numpy)."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crea o ricrea i manifest del dataset sintetico e ne stampa i conteggi.")
    parser.add_argument("-c", "--objects", nargs="+", default=list(OBJECTS))
    parser.add_argument("--synthetic_root", type=Path, default=SYNTHETIC_ROOT)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preview", choices=("render", "composite"), default=None,
                        help="salva anche preview_<sorgente>.png con alcuni campioni di addestramento")
    args = parser.parse_args()
    for obj in args.objects:
        object_dir = args.synthetic_root / obj
        if not object_dir.is_dir():
            print(f"{obj}: {object_dir} non esiste, saltato")
            continue
        rows = load_manifest(object_dir, rebuild=True, val_fraction=args.val_fraction, seed=args.seed)
        print(f"{obj}: {len(rows)} righe in {object_dir / MANIFEST}")
        for (o, category, split), count in sorted(summarize_manifest(rows).items()):
            print(f"    {category:8s} {split:5s} {count}")
        no_real = sum(1 for r in rows if not r["real_image"])
        if no_real:
            print(f"    attenzione: {no_real} righe senza immagine reale (image_source='composite' non userà l'oggetto)")
        if args.preview:
            dataset = SyntheticPairs([r for r in rows if r["split"] == "train"], image_source=args.preview)
            print(f"    anteprima: {preview(dataset, object_dir / f'preview_{args.preview}.png')}")
