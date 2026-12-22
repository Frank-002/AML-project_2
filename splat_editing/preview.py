"""Strumenti per guardare un difetto nel notebook di Colab: primi piani, vista libera e salvataggio del PLY.

Si usano dopo la Cella 14 del notebook (colab/splatpose_colab.ipynb), che crea il difetto:

    from splat_editing import preview
    preview.closeups(g, shown, chosen, info, color0, opac0, DEFECT)   # primi piani dalle viste migliori
    preview.free_view(shown, info, focus=center)                       # camera libera: girare, zoom, spostare il punto
    preview.download_ply(shown, f"/content/unicorn_{DEFECT}.ply")      # file 3D per SuperSplat

Per guardare da vicino un altro punto dell'oggetto, lo si sceglie in un'immagine come nella Cella 13:

    spot = preview.pick_point(shown, info, view=50, x=200, y=150)
    preview.free_view(shown, info, focus=spot)

Per guardare i difetti del generatore (populate.py), ognuno con la posizione e la sua vista 3D:

    preview.show_defects(kinds=["Missing"], count=5, seed=1)

Le funzioni non modificano gli splat che ricevono.
"""

import copy
import json
import math
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.scene.cameras import Camera

PIPE = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
# Oggetti già caricati da show_defects; globals() li conserva anche dopo importlib.reload.
_SCENES = globals().get("_SCENES", {})
SPLAT_TENSORS = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation")


def camera_from_c2w(c2w, fov, size=400):
    """Camera del renderer da una matrice camera-mondo nella convenzione di transforms_train.json (Blender)."""
    c2w = np.array(c2w, dtype=float)
    c2w[:3, 1:3] *= -1  # da Blender (y in alto, si guarda lungo -z) a COLMAP (y in basso, si guarda lungo +z)
    w2c = np.linalg.inv(c2w)
    return Camera(0, w2c[:3, :3].T, w2c[:3, 3], fov, fov, torch.zeros(3, size, size), None, "view", 0)


def orbit_c2w(target, distance, azimuth, elevation, pan_x=0.0, pan_y=0.0):
    """Matrice camera-mondo (Blender) di una camera che guarda `target` da `distance`, con l'asse z in alto.

    Azimut ed elevazione sono in gradi; pan_x e pan_y spostano il punto guardato nel piano dell'immagine,
    in frazioni di `distance`.
    """
    a, e = np.radians(azimuth), np.radians(elevation)
    back = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # dal punto guardato alla camera
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    look = np.asarray(target, dtype=float) + (pan_x * right + pan_y * up) * distance
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, up, back, look + distance * back
    return c2w


@torch.no_grad()
def draw(splat, camera, colors=None, bg=1.0):
    """Immagine RGB (H, W, 3) in [0, 1]; con `colors` ogni gaussiana ha il colore dato (per le maschere)."""
    background = torch.full((3,), float(bg), device="cuda")
    image = render(camera, splat, PIPE, background, override_color=colors)["render"]
    return image.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def _to_numpy(point):
    return torch.as_tensor(point).detach().float().cpu().numpy()


def _camera_distance(transforms, center):
    """Distanza media delle camere di training dal centro dato."""
    positions = np.array([np.array(f["transform_matrix"])[:3, 3] for f in transforms["frames"]])
    return float(np.linalg.norm(positions - center, axis=1).mean())


@torch.no_grad()
def healthy_copy(splat, color0, opac0):
    """Copia dello splat con i colori e le opacità sani (la Cella 14 modifica g sul posto per stain e missing)."""
    healthy = copy.deepcopy(splat)
    healthy._features_dc.data.copy_(color0)
    healthy._opacity.data.copy_(opac0)
    return healthy


@torch.no_grad()
def closeups(splat, shown, chosen, transforms, color0, opac0, title="defect", views=4, step=3, margin=40, size=400):
    """Primi piani del difetto dalle `views` camere di training in cui la parte scelta copre più pixel.

    Per ogni vista: oggetto sano, difetto (lo splat `shown`) e maschera, ritagliati attorno alla maschera.
    Si prova una camera ogni `step`.
    """
    healthy = healthy_copy(splat, color0, opac0)
    fov = transforms["camera_angle_x"]
    cameras = {v: camera_from_c2w(f["transform_matrix"], fov, size)
               for v, f in enumerate(transforms["frames"]) if v % step == 0}
    white = chosen[:, None].float().repeat(1, 3)
    masks = {v: draw(healthy, camera, colors=white, bg=0.0)[..., 0] > 0.5 for v, camera in cameras.items()}
    best = sorted(masks, key=lambda v: masks[v].sum(), reverse=True)[:views]

    fig, ax = plt.subplots(len(best), 3, figsize=(12, 4 * len(best)), squeeze=False)
    for row, v in enumerate(best):
        for a in ax[row]:
            a.axis("off")
        ys, xs = np.nonzero(masks[v])
        if not len(ys):
            ax[row][0].set_title(f"view {v}: the part is not visible")
            continue
        y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin, size)
        x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin, size)
        images = [draw(healthy, cameras[v]), draw(shown, cameras[v]), masks[v]]
        for a, image, name in zip(ax[row], images, ["healthy", title, "mask"]):
            a.imshow(image[y0:y1, x0:x1], cmap="gray", interpolation="nearest")
            a.set_title(f"view {v}: {name}")
    plt.tight_layout()
    plt.show()


@torch.no_grad()
def point_at_pixel(splat, camera, x, y, size=400):
    """Punto 3D della superficie visibile nel pixel (x, y) di `camera`.

    Stessa regola della Cella 14: fra le gaussiane opache che cadono entro 6 pixel si prende la più vicina
    alla camera.
    """
    xyz = splat.get_xyz
    p = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ camera.full_proj_transform
    pixels = (p[:, :2] / p[:, 3:] + 1) / 2 * size
    near = ((pixels - torch.tensor([x, y], device=xyz.device)).norm(dim=1) < 6) & (p[:, 3] > 0) \
        & (splat.get_opacity[:, 0] > 0.5)
    if not near.any():
        raise ValueError(f"Nessuna gaussiana nel pixel ({x}, {y}): scegli un punto sull'oggetto.")
    return xyz[torch.where(near, p[:, 3], torch.inf).argmin()].detach()


@torch.no_grad()
def pick_point(splat, transforms, view, x, y, size=400):
    """Come point_at_pixel, nella camera di training `view`; mostra la vista con il punto segnato."""
    camera = camera_from_c2w(transforms["frames"][view]["transform_matrix"], transforms["camera_angle_x"], size)
    point = point_at_pixel(splat, camera, x, y, size)
    plt.figure(figsize=(5, 5))
    plt.imshow(draw(splat, camera))
    plt.plot(x, y, "r+", markersize=20, markeredgewidth=2)
    plt.title("view {}: x={:.2f}  y={:.2f}  z={:.2f}".format(view, *point.tolist()))
    plt.show()
    return point


def free_view(splat, transforms, focus=None, size=400):
    """Camera libera con i cursori: girare (azimuth, elevation), avvicinarsi (zoom) e spostare in 3D il punto
    attorno a cui si gira (move_x, move_y, move_z, nelle coordinate dell'oggetto, con z in alto).

    Il punto di partenza è il centro dell'oggetto oppure, con focus_on_defect, `focus` (per esempio il punto
    scelto nella Cella 14). Il titolo mostra le coordinate del punto attorno a cui si gira.
    """
    from ipywidgets import Checkbox, FloatSlider, interact

    xyz = splat.get_xyz.detach()
    toy_center = xyz.median(dim=0).values.cpu().numpy()
    focus_point = toy_center if focus is None else _to_numpy(focus)
    # Metà dell'ingombro dell'oggetto (senza le gaussiane isolate più lontane): l'escursione dei cursori.
    reach = float((xyz.quantile(0.98, dim=0) - xyz.quantile(0.02, dim=0)).max().item()) / 2
    distance = _camera_distance(transforms, toy_center)
    fov = transforms["camera_angle_x"]

    def slider(value, low, high, step):
        return FloatSlider(value=value, min=low, max=high, step=step, continuous_update=True)

    move = round(reach, 2)
    @interact(azimuth=slider(30, 0, 360, 5), elevation=slider(20, -85, 85, 5), zoom=slider(1.0, 0.5, 6.0, 0.1),
              move_x=slider(0, -move, move, 0.01), move_y=slider(0, -move, move, 0.01),
              move_z=slider(0, -move, move, 0.01), focus_on_defect=Checkbox(value=focus is not None))
    def show(azimuth, elevation, zoom, move_x, move_y, move_z, focus_on_defect):
        target = (focus_point if focus_on_defect else toy_center) + np.array([move_x, move_y, move_z])
        c2w = orbit_c2w(target, distance / zoom, azimuth, elevation)
        plt.figure(figsize=(6, 6))
        plt.imshow(draw(splat, camera_from_c2w(c2w, fov, size)))
        plt.title("turning around x={:.2f}  y={:.2f}  z={:.2f}".format(*target))
        plt.axis("off")
        plt.show()


@torch.no_grad()
def save_ply(splat, path, min_opacity=0.01):
    """Salva lo splat senza le gaussiane rese invisibili dal difetto; restituisce (tenute, tolte)."""
    out = copy.deepcopy(splat)
    keep = out.get_opacity[:, 0] > min_opacity
    for name in SPLAT_TENSORS:
        setattr(out, name, torch.nn.Parameter(getattr(out, name)[keep]))
    out.save_ply(str(path))
    return int(keep.sum()), int((~keep).sum())


def download_ply(splat, path):
    """Salva lo splat (vedi save_ply) e lo scarica dal browser (solo su Colab)."""
    kept, removed = save_ply(splat, path)
    print(f"{kept:,} gaussiane tenute, {removed:,} tolte: {path}")
    from google.colab import files
    files.download(str(path))


@torch.no_grad()
def show_where(healthy, shown, mask_splat, selected, transforms, title, step=10, margin=30):
    """Dove si trova un difetto: oggetto sano con il contorno in rosso, difetto e primo piano.

    Si usa la camera di training (una ogni `step`) da cui il difetto si vede di più. Restituisce il centro del
    difetto, da usare come `focus` di free_view.
    """
    middle = mask_splat.get_xyz[selected].mean(dim=0).detach()
    white = torch.zeros_like(mask_splat.get_xyz)
    white[selected] = 1
    best = None
    for frame in transforms["frames"][::step]:
        c2w = np.array(frame["transform_matrix"])
        camera = camera_from_c2w(c2w, transforms["camera_angle_x"])
        mask = draw(mask_splat, camera, colors=white, bg=0.0)[..., 0] >= 0.1
        if best is None or mask.sum() > best[0].sum():
            best = mask, camera, c2w
    mask, camera, c2w = best
    if not mask.any():
        print(f"{title}: hidden from these cameras")
        return middle
    defect = draw(shown, camera)
    ys, xs = np.nonzero(mask)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(draw(healthy, camera))
    ax[0].contour(mask.astype(float), [0.5], colors="red", linewidths=2)
    ax[1].imshow(defect)
    ax[2].imshow(defect[max(ys.min() - margin, 0):ys.max() + margin, max(xs.min() - margin, 0):xs.max() + margin])
    for a, name in zip(ax, [f"{title}: where it is (healthy toy)", "with the defect", "close-up"]):
        a.set_title(name)
        a.axis("off")
    plt.show()
    # Valori dei cursori di free_view che guardano il difetto dallo stesso lato.
    x, y, z = c2w[:3, 3] - _to_numpy(middle)
    azimuth = round(math.degrees(math.atan2(y, x)) % 360 / 5) * 5
    elevation = round(math.degrees(math.atan2(z, math.hypot(x, y))) / 5) * 5
    print(f"To see it below: azimuth = {azimuth}, elevation = {elevation}, zoom = 3")
    return middle


def show_defects(obj="02Unicorn", kinds=("Missing",), count=5, seed=0):
    """Rifà i primi `count` difetti di populate.py e mostra per ognuno posizione, primo piano e vista 3D.

    Con lo stesso seme sono gli stessi difetti salvati dal generatore. Restituisce gli splat, per download_ply.
    """
    from . import populate

    if obj not in _SCENES:
        with torch.no_grad():
            _SCENES[obj] = populate.Scene(obj)
    clean = _SCENES[obj].clean
    params = json.loads(populate.PARAMS.read_text(encoding="utf-8"))[obj]
    transforms = json.loads((populate.DATA_ROOT / obj / "transforms_train.json").read_text(encoding="utf-8"))
    places = populate.find_places(clean, seed)
    toys = {}
    for kind in kinds:
        if kind not in places:
            print(f"{kind}: no places on {obj}, skipped")
            continue
        for i in range(count):
            defect = populate.make_defect(kind, i, seed, clean, places, params)
            if defect is None:
                print(f"{kind} {i}: could not be made")
                continue
            toys[kind, i], mask_splat, selected = defect
            print(f"========== {kind} {i} (seed {seed}) ==========")
            middle = show_where(clean, toys[kind, i], mask_splat, selected, transforms, f"{kind} {i}")
            free_view(toys[kind, i], transforms, focus=middle)
    return toys
