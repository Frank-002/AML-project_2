"""Difetti sintetici di Unicorn, generati sullo splat fine creato da refine_splat.py.

Esempi: python -m splat_editing.generate (tutte le varianti); python -m splat_editing.generate --burr burr_002
Con --ply si salva anche lo splat 3D di ogni variante (in OUTPUT_DIR/ply), da aprire per esempio in SuperSplat.
"""

import argparse
from filecmp import cmp
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import max_pool2d
from torchvision.transforms.functional import to_pil_image

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.scene import GaussianModel
from gaussian_splatting.scene.dataset_readers import readCamerasFromTransforms
from gaussian_splatting.utils.camera_utils import loadCam
from pose_estimation import checkpoint_path, load_render_settings
from project_paths import project_path
from .edits import (apply_burr, apply_fringe, apply_lamella, apply_missing, apply_missing_capped, apply_stain, find_edge,
                    select_patch, select_stain, surface_frame)


# Punti della superficie di Unicorn: gli stessi del primo prototipo, per il confronto prima/dopo.
STAIN_CENTERS = {
    "stain_001": (0.26, -0.17, -0.21),  # fianco
    "stain_002": (0.255, 0.295, 0.242),  # collo
}
# Vernici delle macchie del test set di MAD-Sim per Unicorn: colore medio del nucleo delle macchie (pixel ad almeno
# 2 px dal bordo della maschera). Le stesse vernici hanno lo stesso colore anche su Mallard, Owl e Cat, su
# plastica grigia o nera. Si parte dai colori del test set, come concordato con il TA.
STAIN_PAINTS = {
    "rosso": (0.61, 0.20, 0.17),  # il più frequente: 18 immagini su 33
    "blu": (0.19, 0.21, 0.62),
    "verde": (0.18, 0.62, 0.18),
    "giallo": (0.61, 0.52, 0.18),
}
STAIN_COLORS = {"stain_001": "rosso", "stain_002": "blu"}
# Raggio con cui l'area mediana delle macchie sintetiche coincide con quella del test set (circa 360 px).
STAIN_RADIUS = 0.045
# Forma casuale delle macchie (formato di sample_stain), tarata su Unicorn: raggio, rapporto fra i semiassi e
# ampiezza massima delle onde sul contorno. calibrate.py la adatta a ogni oggetto (raggio e allungamento).
STAIN_SHAPE = dict(radius=(0.028, 0.06), elongation=(1.0, 2.0), wave=0.08)

# Bave a frangia, tarate sulle bave del test set di Unicorn (area mediana 690 px, compattezza 0.17, 2 pezzi):
# la frangia copre dal 70% al 100% dello spigolo, con 20-35 punte per unità di lunghezza; la striscia di base
# compare nel 30% dei casi ed è stretta, perché larga sembra un'asse.
BURR_FRINGE = dict(cover=(0.7, 1.0), density=(20, 35), width=(0.020, 0.045), length=(0.05, 0.14), tilt=25,
                   yaw=20, band_probability=0.3, band=(0.010, 0.025))
# Bave a lobo, come quelle del test set di Mallard, Owl e Cat: un lembo pieno a mezzaluna con il bordo dentellato.
# Sono punte larghe e fitte che si sovrappongono, più lunghe al centro del tratto (profilo ad arco); con punte
# strette restavano spazi a V e la forma era un pettine (compattezza 0.11-0.19 contro 0.26-0.31 del test set).
BURR_LOBE = dict(cover=(0.5, 0.9), density=(50, 70), width=(0.05, 0.09), length=(0.04, 0.10), tilt=8, yaw=8,
                 band_probability=0.0, band=(0.010, 0.025), arch=True)
# burr_003: frangia sullo spigolo esterno della zampa anteriore, dove stanno burr_001 e burr_002.
BURR_003 = dict(point=(0.28, 0.43, -0.47), direction=(0.0, 1.0, 0.0), seed=3)
# Nel test set di MAD-Sim le bave si vedono quasi sempre contro lo sfondo (91% delle maschere con almeno il 20%
# di sfondo attorno) e raramente sono piccolissime (10° percentile 186 px): le altre viste non si tengono.
MIN_BURR_AREA = 150
MIN_BURR_BACKGROUND = 0.2
# missing_001: corno tolto senza coperchio (si vede dentro la testa), tenuto per il confronto; missing_002: con coperchio.
VARIANT_IDS = (*STAIN_CENTERS, "missing_001", "missing_002", "burr_001", "burr_002", "burr_003")
VIEWS = (92, 98, 100)
# Un pixel entra nella maschera se le gaussiane del difetto ne coprono almeno il 10% (metodo della traccia:
# difetto in bianco, resto della scena in nero). Scelta con compare_mask_rules sullo splat fine, 35 viste:
# fra le soglie provate (0.5, 0.3, 0.2, 0.1), 0.1 è la più alta, cioè la maschera più stretta, che non lascia
# fuori pixel visibilmente cambiati per nessuno dei tre tipi (mediana 0%); con 0.5 restavano fuori il 37% per
# le macchie e il 30% per le bave. Sulle macchie la maschera coincide con quella visibile (1% di pixel
# invariati), come nelle maschere del test set, senza alone.
MASK_COVERAGE = 0.1

# Percorsi predefiniti. Dalla cartella della baseline (seed 0) si leggono solo le impostazioni di render;
# le varianti e i riferimenti sani si rendono dallo splat fine.
DATA_ROOT = Path(project_path("MAD-Sim_3dgs"))
MODEL_DIR = DATA_ROOT / "results_baseline_windows_0" / "02Unicorn"
SPLAT_PATH = DATA_ROOT / "results_finer_0" / "02Unicorn" / "point_cloud.ply"
DATA_DIR = DATA_ROOT / "02Unicorn"
# Cartella nuova: il prototipo sullo splat della baseline resta in synthetic/02Unicorn per il confronto.
OUTPUT_DIR = DATA_ROOT / "synthetic_finer" / "02Unicorn"


def select_unicorn_horn(splat):
    """Cilindro attorno al corno, dalla base del cono alla punta (coordinate di Unicorn).

    Il limite inferiore è dove finisce la testa: fino a z = 0.74 le gaussiane arrivano a circa 0.19
    dall'asse del corno (è il piano della testa), da 0.74 in su restano entro 0.09 (è solo il cono).
    Il vecchio limite z >= 0.65 includeva anche un pezzo del piano della testa attorno alla base:
    la maschera lo marcava come mancante anche se l'immagine lì non cambiava. Sopra la testa c'è
    solo il corno, quindi il raggio del cilindro (0.125) non cattura altro.
    """
    x, y, z = splat.get_xyz.unbind(dim=1)
    inside_radius = (x - 0.096).square() + (y - 0.271).square() <= 0.125**2
    return inside_radius & (z >= 0.75) & (z <= 1.08)


def publish_samples(staging, output):
    """Aggiunge i nuovi file e conserva quelli già presenti se identici."""
    new_files = []
    for source in sorted(staging.rglob("*")):
        if source.is_file():
            target = output / source.relative_to(staging)
            if not target.exists():
                new_files.append((source, target))
            elif not cmp(source, target, shallow=False):
                raise ValueError(f"{target} contiene già dati diversi: verifica la variante e il checkpoint.")
    for source, target in new_files:
        target.parent.mkdir(parents=True, exist_ok=True)
        source.replace(target)


def load_scene(model_dir, data_dir, views, splat_path=SPLAT_PATH):
    """Carica lo splat pulito e le camere di training richieste, con le impostazioni di render della baseline.

    Per default lo splat è quello fine; con splat_path=None si usa lo splat di SplatPose a 30.000 iterazioni.
    """
    dataset, pipeline, background = load_render_settings(str(model_dir))
    clean = GaussianModel(dataset.sh_degree)
    if splat_path is None:
        splat_path = checkpoint_path(model_dir, 30000)
    if not Path(splat_path).is_file():
        raise FileNotFoundError(f"{splat_path} non esiste: crealo con python -m splat_editing.refine_splat.")
    clean.load_ply(str(splat_path))
    infos = readCamerasFromTransforms(str(data_dir.resolve()), "transforms_train.json", dataset.white_background)
    cameras = {idx: loadCam(dataset, idx, infos[idx], 1.0) for idx in views}
    return clean, cameras, pipeline, background


def render_coverage(splat, selected, cameras, pipeline, black):
    """Proietta le gaussiane del difetto in bianco mantenendo le occlusioni di tutta la scena.

    Restituisce per ogni vista la copertura in [0, 1]: quanto ogni pixel è occupato
    dalle gaussiane selezionate, con tutte le altre rese in nero davanti o dietro.
    """
    colors = torch.zeros_like(splat.get_xyz)
    colors[selected] = 1
    return {idx: render(camera, splat, pipeline, black, override_color=colors)["render"][0]
            for idx, camera in cameras.items()}


def render_masks(splat, selected, cameras, pipeline, black):
    """Maschere binarie: i pixel coperti dalle gaussiane del difetto almeno per MASK_COVERAGE."""
    coverage = render_coverage(splat, selected, cameras, pipeline, black)
    return {idx: values >= MASK_COVERAGE for idx, values in coverage.items()}


def sample_stain(rng, shape=STAIN_SHAPE):
    """Parametri casuali di una macchia: raggio, allungamento, angolo e onde di edits.select_stain."""
    return dict(radius=rng.uniform(*shape["radius"]), elongation=rng.uniform(*shape["elongation"]),
                angle=rng.uniform(0, math.pi),
                waves=[(k, rng.uniform(0, shape["wave"]), rng.uniform(0, 2 * math.pi)) for k in (2, 3, 4)])


def sample_fringe(rng, length, config=BURR_FRINGE):
    """Parametri casuali di una bava su uno spigolo lungo `length` (formato di edits.apply_fringe).

    Con config["arch"] le punte sono più lunghe al centro del tratto coperto (bava a lobo).
    """
    cover = rng.uniform(*config["cover"]) * length
    offset = rng.uniform(0, length - cover)
    band = rng.uniform(*config["band"]) if rng.uniform() < config["band_probability"] else None
    count = max(1, round(rng.uniform(*config["density"]) * cover))
    spikes = []
    for k in range(count):
        # Punte distribuite in modo regolare lungo il tratto coperto, ciascuna spostata un po' a caso.
        position = min(max((k + 0.5 + rng.uniform(-0.3, 0.3)) / count, 0), 1)
        # Arco: lunghezza proporzionale a sin(pi * posizione), senza scendere sotto il 15% agli estremi.
        profile = max(math.sin(math.pi * position), 0.15) if config.get("arch") else 1.0
        spikes.append(dict(at=offset + cover * position, width=rng.uniform(*config["width"]),
                           length=rng.uniform(*config["length"]) * profile,
                           tilt=rng.uniform(-config["tilt"], config["tilt"]),
                           yaw=rng.uniform(-config["yaw"], config["yaw"])))
    return dict(offset=offset, cover=cover, band=band, spikes=spikes)


def burr_visible(image, mask):
    """Vero se la bava è abbastanza grande e sporge contro lo sfondo (anello di 3 px attorno alla maschera)."""
    if mask.sum() < MIN_BURR_AREA:
        return False
    grown = max_pool2d(mask[None, None].float(), kernel_size=7, stride=1, padding=3)[0, 0] > 0
    background = image.clamp(0, 1).min(dim=0).values > 0.95
    return background[grown & ~mask].float().mean().item() >= MIN_BURR_BACKGROUND


@torch.no_grad()
def build_variant(clean, variant_id):
    """Costruisce una variante difettosa a partire dallo splat pulito.

    Restituisce (categoria, splat modificato, splat da cui rendere la maschera,
    gaussiane del difetto in quello splat). La maschera non viene sempre dallo
    stesso splat: il corno si misura sullo splat pulito, dove è ancora visibile;
    le bave sullo splat modificato, l'unico che contiene le gaussiane aggiunte.
    """
    if variant_id == "missing_001":
        selected = select_unicorn_horn(clean)
        return "Missing", apply_missing(clean, selected), clean, selected
    if variant_id == "missing_002":
        # Stesso corno, con il buco chiuso da un coperchio: la maschera resta quella del pezzo tolto.
        selected = select_unicorn_horn(clean)
        return "Missing", apply_missing_capped(clean, selected), clean, selected
    if variant_id in ("burr_001", "burr_002"):
        # Bordo esterno della zampa anteriore, nel sistema 3D di Unicorn.
        patch = select_patch(clean, (0.286, 0.466, -0.470), radius=0.015)
        donors = patch & (clean.get_opacity[:, 0] >= 0.5)
        if variant_id == "burr_001":
            # Esempio negativo per il report: copie sfocate delle gaussiane locali, poco realistiche.
            edited = apply_burr(clean, donors, offset=(0.020, 0.053, 0.031), base_width=0.011)
        else:
            edited = apply_lamella(
                clean, donors,
                base_start=(0.279, 0.464, -0.516),
                base_end=(0.279, 0.454, -0.431),
                tip=(0.283, 0.515, -0.396),
                thickness=0.0016,
            )
        # Le gaussiane aggiunte stanno in coda allo splat modificato.
        added = slice(len(clean.get_xyz), None)
        return "Burrs", edited, edited, added
    if variant_id == "burr_003":
        frame = surface_frame(clean, BURR_003["point"])
        edge = find_edge(clean, frame, BURR_003["direction"])
        if edge is None:
            raise ValueError("burr_003: nessuno spigolo dritto e libero nella direzione indicata.")
        start, end, outward = edge
        fringe = sample_fringe(np.random.default_rng(BURR_003["seed"]), torch.linalg.vector_norm(end - start).item())
        edited = apply_fringe(clean, start, end, outward, frame.normal, fringe)
        return "Burrs", edited, edited, slice(len(clean.get_xyz), None)
    if variant_id in STAIN_CENTERS:
        # Macchia appoggiata alla superficie, con centro e normale presi dalla superficie stimata.
        frame = surface_frame(clean, STAIN_CENTERS[variant_id])
        selected = select_stain(clean, frame.center, frame.normal, STAIN_RADIUS)
        paint = STAIN_PAINTS[STAIN_COLORS[variant_id]]
        return "Stains", apply_stain(clean, selected, paint), clean, selected
    raise ValueError(f"Variante sconosciuta: {variant_id}. Disponibili: {', '.join(VARIANT_IDS)}.")


@torch.no_grad()
def generate_defects(model_dir, data_dir, output_dir, variant_ids, splat_path=SPLAT_PATH, save_ply=False):
    """Rende i riferimenti sani e, per ogni variante, immagini difettose e maschere nelle viste VIEWS."""
    clean, cameras, pipeline, background = load_scene(model_dir, data_dir, VIEWS, splat_path)
    black = torch.zeros_like(background)

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        staging = Path(temp)
        good = staging / "train" / "good"
        good.mkdir(parents=True)
        # Il loader MAD legge le pose nello stesso ordine alfabetico delle immagini sane.
        transforms = json.loads((data_dir / "transforms_train.json").read_text(encoding="utf-8"))
        frames = []
        for idx, camera in cameras.items():
            name = f"view_{idx:03d}.png"
            reference = render(camera, clean, pipeline, background)["render"]
            to_pil_image(reference.clamp(0, 1).cpu()).save(good / name)
            frames.append({**transforms["frames"][idx], "file_path": f"./train/good/{name}"})
        transforms["frames"] = frames
        (staging / "transforms.json").write_text(json.dumps(transforms, indent=2), encoding="utf-8")

        for variant_id in variant_ids:
            category, edited, mask_splat, mask_selected = build_variant(clean, variant_id)
            if save_ply:
                # Fuori dalla cartella temporanea: lo splat si sovrascrive a ogni esecuzione, non è un campione.
                (output_dir / "ply").mkdir(parents=True, exist_ok=True)
                edited.save_ply(str(output_dir / "ply" / f"{variant_id}.ply"))
            masks = render_masks(mask_splat, mask_selected, cameras, pipeline, black)
            for idx, camera in cameras.items():
                stem = f"{variant_id}_view_{idx:03d}"
                defect = render(camera, edited, pipeline, background)["render"]
                mask = masks[idx]
                pixels = mask.sum().item()
                # Le bave si tengono solo dove sono visibili come nel test set di MAD-Sim; gli altri difetti se non nascosti.
                visible = burr_visible(defect, mask) if category == "Burrs" else pixels > 0
                if visible:
                    image_dir = Path("test") / category
                    mask_dir = Path("ground_truth") / category
                    opposite_dir = Path("qualitative/occluded") / category
                else:
                    image_dir = mask_dir = Path("qualitative/occluded") / category
                    opposite_dir = Path("test") / category
                if (output_dir / opposite_dir / f"{stem}.png").exists():
                    raise ValueError(f"{stem} esiste già con una diversa visibilità.")
                (staging / image_dir).mkdir(parents=True, exist_ok=True)
                (staging / mask_dir).mkdir(parents=True, exist_ok=True)
                to_pil_image(defect.clamp(0, 1).cpu()).save(staging / image_dir / f"{stem}.png")
                to_pil_image(mask.byte().mul(255).cpu()).save(staging / mask_dir / f"{stem}_mask.png")
                print(f"{image_dir / stem}: {pixels} pixel nella maschera")

        publish_samples(staging, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera immagini, riferimenti sani e maschere di Unicorn.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stain", choices=STAIN_CENTERS, help="genera solo una macchia")
    group.add_argument("--missing", choices=["missing_001", "missing_002"],
                       help="genera solo il corno mancante (missing_002: con il buco chiuso)")
    group.add_argument("--burr", choices=["burr_001", "burr_002", "burr_003"], help="genera solo una bava sulla zampa")
    parser.add_argument("--ply", action="store_true", help="salva anche lo splat 3D di ogni variante in OUTPUT_DIR/ply")
    args = parser.parse_args()
    selected_id = args.stain or args.missing or args.burr
    generate_defects(
        model_dir=MODEL_DIR,
        data_dir=DATA_DIR,
        output_dir=OUTPUT_DIR,
        # Senza argomenti si generano tutte le varianti (prima solo le macchie).
        variant_ids=[selected_id] if selected_id else VARIANT_IDS,
        save_ply=args.ply,
    )
