"""Difetti sintetici di Unicorn, generati sullo splat fine creato da refine_splat.py.

Esempi: python -m splat_editing.generate (tutte le varianti); python -m splat_editing.generate --burr burr_002
"""

import argparse
from filecmp import cmp
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torchvision.transforms.functional import to_pil_image

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.scene import GaussianModel
from gaussian_splatting.scene.dataset_readers import readCamerasFromTransforms
from gaussian_splatting.utils.camera_utils import loadCam
from pose_estimation import checkpoint_path, load_render_settings
from project_paths import project_path
from .edits import (apply_burr, apply_lamella, apply_missing, apply_tint, select_patch, select_stain,
                    surface_frame)


# Punti della superficie di Unicorn: gli stessi del primo prototipo, per il confronto prima/dopo.
STAIN_CENTERS = {
    "stain_001": (0.26, -0.17, -0.21),  # fianco
    "stain_002": (0.255, 0.295, 0.242),  # collo
}
# Tinte delle macchie reali del test set di MAD-Sim Unicorn: rapporto canale per canale fra il nucleo della
# macchia (pixel ad almeno 2 px dal bordo della maschera) e la superficie attorno. Si parte dagli stessi
# colori del test set, come concordato con il TA; la generalizzazione ad altri colori viene dopo.
STAIN_TINTS = {
    "rosso": (0.97, 0.32, 0.27),  # il più frequente: 18 immagini su 33
    "blu": (0.30, 0.32, 0.96),
    "verde": (0.28, 0.96, 0.28),
    "giallo": (0.95, 0.81, 0.27),
}
STAIN_COLORS = {"stain_001": "rosso", "stain_002": "blu"}
# Raggio con cui l'area mediana delle macchie sintetiche coincide con quella reale (circa 360 px).
STAIN_RADIUS = 0.045
VARIANT_IDS = (*STAIN_CENTERS, "missing_001", "burr_001", "burr_002")
VIEWS = (92, 98, 100)
# Un pixel entra nella maschera se le gaussiane del difetto ne coprono almeno il 10% (metodo della traccia:
# difetto in bianco, resto della scena in nero). Scelta con compare_mask_rules sullo splat fine, 35 viste:
# fra le soglie provate (0.5, 0.3, 0.2, 0.1), 0.1 è la più alta, cioè la maschera più stretta, che non lascia
# fuori pixel visibilmente cambiati per nessuno dei tre tipi (mediana 0%); con 0.5 restavano fuori il 32% per
# le macchie e il 30% per le bave. Sulle macchie la maschera coincide con quella visibile (1% di pixel
# invariati), come nelle maschere reali senza alone.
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
    if variant_id in STAIN_CENTERS:
        # Macchia appoggiata alla superficie: centro e normale vengono dalla superficie stimata,
        # il colore della plastica viene moltiplicato per una tinta misurata sulle macchie reali.
        frame = surface_frame(clean, STAIN_CENTERS[variant_id])
        selected = select_stain(clean, frame.center, frame.normal, STAIN_RADIUS)
        tint = STAIN_TINTS[STAIN_COLORS[variant_id]]
        return "Stains", apply_tint(clean, selected, tint), clean, selected
    raise ValueError(f"Variante sconosciuta: {variant_id}. Disponibili: {', '.join(VARIANT_IDS)}.")


@torch.no_grad()
def generate_defects(model_dir, data_dir, output_dir, variant_ids, splat_path=SPLAT_PATH):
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
            masks = render_masks(mask_splat, mask_selected, cameras, pipeline, black)
            for idx, camera in cameras.items():
                stem = f"{variant_id}_view_{idx:03d}"
                defect = render(camera, edited, pipeline, background)["render"]
                mask = masks[idx]
                pixels = mask.sum().item()
                if pixels:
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
    group.add_argument("--missing", choices=["missing_001"], help="genera solo il corno mancante")
    group.add_argument("--burr", choices=["burr_001", "burr_002"], help="genera solo una bava sulla zampa")
    args = parser.parse_args()
    selected_id = args.stain or args.missing or args.burr
    generate_defects(
        model_dir=MODEL_DIR,
        data_dir=DATA_DIR,
        output_dir=OUTPUT_DIR,
        # Senza argomenti si generano tutte le varianti (prima solo le macchie).
        variant_ids=[selected_id] if selected_id else VARIANT_IDS,
    )
