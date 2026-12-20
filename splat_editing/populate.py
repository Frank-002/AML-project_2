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
from scipy import ndimage
import torch
from torchvision.transforms.functional import to_pil_image

from gaussian_splatting.gaussian_renderer import render
from .calibrate import PARAMS, Scene, edge_length, find_edges, surface_points
from .edits import apply_fringe, apply_missing_capped, apply_stain, select_stain
from .generate import DATA_ROOT, burr_visible, render_masks, sample_fringe, sample_stain

KINDS = ("Stains", "Burrs", "Missing")
PIECE_LENGTH = (0.06, 0.35)   # quanto sporge il pezzo tolto, in unità della scena (il corno di Unicorn: 0.33)
PIECE_SIZE = 0.45             # dimensione massima del pezzo in ogni direzione
VOXEL = 0.01                  # due gaussiane più distanti di così, senza altre in mezzo, sono parti separate
MIN_GAUSSIANS = 200           # sotto questo numero non è un pezzo, ma qualche gaussiana isolata
MIN_PIXELS = 100              # viste in cui il difetto è più piccolo di così non si salvano
TRIES = 50                    # quante volte si riprova se la scelta casuale non va bene


def random_piece(splat, rng):
    """Pezzo che sporge, tagliato dritto: la parte oltre un punto a caso lungo uno degli assi x, y, z.

    Si tiene solo la parte collegata al punto (per esempio un piede, non anche quello accanto). Se è troppo
    grande non è una sporgenza ma il corpo dell'oggetto, e si prova un altro punto.
    """
    xyz, visible = splat.get_xyz, splat.get_opacity[:, 0] >= 0.1
    candidates = (splat.get_opacity[:, 0] >= 0.5).nonzero()[:, 0]
    # La direzione si sceglie prima: altrimenti uscirebbe quasi sempre la sporgenza più facile (il corno di Unicorn).
    axis, sign = rng.integers(3), rng.choice((-1, 1))
    reach = PIECE_SIZE + 5 * VOXEL
    for _ in range(300):
        offset = xyz - xyz[candidates[rng.integers(len(candidates))]]
        height = sign * offset[:, axis]
        beyond = (visible & (height > 0) & (offset.abs() < reach).all(dim=1)).nonzero()[:, 0]
        if len(beyond) < MIN_GAUSSIANS:
            continue
        # Parti collegate: si riempie una griglia 3D e si numerano i gruppi di celle vicine.
        cells = ((offset[beyond] + reach) / VOXEL).long().cpu().numpy()
        grid = np.zeros((int(2 * reach / VOXEL) + 1,) * 3, bool)
        grid[tuple(cells.T)] = True
        part = ndimage.label(grid)[0][tuple(cells.T)]
        nearest = offset[beyond].norm(dim=1).argmin().item()
        piece = beyond[torch.as_tensor(part == part[nearest], device=xyz.device)]
        low, high = xyz[piece].min(dim=0).values, xyz[piece].max(dim=0).values
        if len(piece) >= MIN_GAUSSIANS and (high - low).max() <= PIECE_SIZE \
                and PIECE_LENGTH[0] <= height[piece].max() <= PIECE_LENGTH[1]:
            # Con il pezzo si toglie tutto ciò che gli sta dentro o a ridosso, anche se staccato o quasi trasparente
            # (altrimenti resta un'ombra). Si salvano solo le parti vicine che escono da questa zona.
            selected = (height > 0) & ((xyz > low - 4 * VOXEL) & (xyz < high + 4 * VOXEL)).all(dim=1)
            others = np.unique(part[~selected[beyond].cpu().numpy()])
            selected[beyond[torch.as_tensor(np.isin(part, others), device=xyz.device)]] = False
            selected[piece] = True
            return selected
    raise ValueError("Nessuna sporgenza adatta trovata.")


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
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # coperchio che sporge o non chiude: si prova un altro pezzo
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
