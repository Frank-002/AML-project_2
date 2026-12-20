"""Generatore di difetti casuali: un solo ciclo per macchie, bave e pezzi mancanti.

Per ogni difetto sceglie a caso punto, forma e colore, lo crea con le funzioni di edits.py e salva alcune viste:

    test/<tipo>/<nome>.png                immagine con il difetto
    reference/<tipo>/<nome>.png           oggetto sano, stessa vista
    ground_truth/<tipo>/<nome>_mask.png   maschera

Serve lo splat fine (refine_splat.py). Rilanciandolo, i difetti già salvati si saltano.

Esempio: python -m splat_editing.populate -c 02Unicorn -n 5
"""

import argparse
from itertools import islice
import json
import warnings

import numpy as np
import torch
from torchvision.transforms.functional import to_pil_image

from gaussian_splatting.gaussian_renderer import render
from .calibrate import PARAMS, Scene, edge_length, find_edges, surface_points
from .edits import apply_fringe, apply_missing_capped, apply_stain, select_sphere, select_stain
from .generate import DATA_ROOT, burr_visible, render_masks, sample_fringe, sample_stain

KINDS = ("Stains", "Burrs", "Missing")
MISSING_DEPTH = (0.08, 0.25)  # lunghezza del pezzo tolto, in unità della scena (il corno di Unicorn è circa 0.33)
MIN_GAUSSIANS = 200           # sotto questo numero non è un pezzo, ma qualche gaussiana isolata
MIN_PIXELS = 100              # viste in cui il difetto è più piccolo di così non si salvano
TRIES = 50                    # quante volte si riprova se la scelta casuale non va bene


def random_piece(splat, rng):
    """Pezzo che sporge: la punta dell'oggetto in una direzione a caso, tagliata con un piano."""
    xyz = splat.get_xyz
    direction = xyz.new_tensor(rng.normal(size=3))
    height = xyz @ (direction / direction.norm())
    tip = torch.where(splat.get_opacity[:, 0] >= 0.5, height, -torch.inf).argmax()
    depth = rng.uniform(*MISSING_DEPTH)
    # La sfera evita di togliere anche altre sporgenze alla stessa altezza.
    selected = select_sphere(splat, xyz[tip], 2 * depth) & (height > height[tip] - depth)
    if selected.sum() < MIN_GAUSSIANS:
        raise ValueError("Il pezzo scelto è troppo piccolo.")
    return selected


def random_defect(kind, clean, points, edges, params, rng):
    """Crea un difetto casuale: splat modificato, splat da cui rendere la maschera, gaussiane del difetto."""
    if kind == "Stains":
        point = points[rng.integers(len(points))]
        paint = params["stains"]["paints"][rng.integers(len(params["stains"]["paints"]))]
        selected = select_stain(clean, point.center, point.normal, **sample_stain(rng, params["stains"]["shape"]))
        return apply_stain(clean, selected, paint["color"]), clean, selected
    if kind == "Burrs":
        edge = edges[rng.integers(len(edges))]
        edited = apply_fringe(clean, *edge, sample_fringe(rng, edge_length(edge), params["burrs"]["fringe"]))
        return edited, edited, slice(len(clean.get_xyz), None)  # le gaussiane nuove sono in coda
    selected = random_piece(clean, rng)
    return apply_missing_capped(clean, selected), clean, selected


def save_views(scene, kind, name, defect, count, rng, output):
    """Salva immagine, riferimento e maschera da `count` viste a caso in cui il difetto si vede."""
    edited, mask_splat, selected = defect
    saved = 0
    for view in rng.permutation(list(scene.cameras)).tolist():
        camera = scene.cameras[view]
        mask = render_masks(mask_splat, selected, {view: camera}, scene.pipeline, scene.black)[view]
        image = render(camera, edited, scene.pipeline, scene.background)["render"].clamp(0, 1)
        if mask.sum() < MIN_PIXELS or (kind == "Burrs" and not burr_visible(image, mask)):
            continue
        reference = render(camera, scene.clean, scene.pipeline, scene.background)["render"].clamp(0, 1)
        stem = f"{name}_view_{view:03d}"
        for path, picture in ((output / "ground_truth" / kind / f"{stem}_mask.png", mask.byte().mul(255)),
                              (output / "reference" / kind / f"{stem}.png", reference),
                              (output / "test" / kind / f"{stem}.png", image)):
            path.parent.mkdir(parents=True, exist_ok=True)
            to_pil_image(picture.cpu()).save(path)
        saved += 1
        if saved == count:
            break
    return saved


@torch.no_grad()
def populate(obj, count, views, seed=0):
    """Crea `count` difetti per tipo, ciascuno visto da `views` camere."""
    params = json.loads(PARAMS.read_text(encoding="utf-8"))[obj]
    output = DATA_ROOT / "synthetic_random" / obj
    scene = Scene(obj)
    points = list(islice(surface_points(scene.clean, seed, 20000), 200))
    edges = find_edges(scene.clean)[0]
    # Se il taglio non è piano il coperchio sporgerebbe: si prova un altro pezzo.
    warnings.filterwarnings("error", message="Il bordo del buco non è piano")
    for kind in KINDS:
        for i in range(count):
            name = f"{kind.lower()}_s{seed}_{i:04d}"
            if any((output / "test" / kind).glob(f"{name}_view_*.png")):
                continue
            rng = np.random.default_rng([seed, KINDS.index(kind), i])
            saved = 0
            for _ in range(TRIES):
                try:
                    defect = random_defect(kind, scene.clean, points, edges, params, rng)
                except (ValueError, UserWarning):
                    continue
                saved = save_views(scene, kind, name, defect, views, rng, output)
                if saved:
                    break
            print(f"{name}: {saved} viste", flush=True)
    print(f"Dataset in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera difetti casuali con maschere e riferimenti sani.")
    parser.add_argument("-c", "--object", default="02Unicorn", help="oggetto (default: 02Unicorn)")
    parser.add_argument("-n", "--count", type=int, default=5, help="difetti per tipo (default: 5)")
    parser.add_argument("--views", type=int, default=5, help="viste per difetto (default: 5)")
    parser.add_argument("--seed", type=int, default=0, help="un altro seme dà altri difetti (default: 0)")
    args = parser.parse_args()
    populate(args.object, args.count, args.views, args.seed)
