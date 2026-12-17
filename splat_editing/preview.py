"""Strumenti per guardare un difetto nel notebook di Colab: primi piani, vista libera e salvataggio del PLY.

Si usano dopo la Cella 14 del notebook (colab/splatpose_colab.ipynb), che crea il difetto:

    from splat_editing import preview
    preview.closeups(g, shown, chosen, info, color0, opac0, DEFECT)   # primi piani dalle viste migliori
    preview.free_view(shown, info, focus=center)                       # camera libera: girare, zoom, spostare il punto
    preview.download_ply(shown, f"/content/unicorn_{DEFECT}.ply")      # file 3D per SuperSplat

Per guardare da vicino un altro punto dell'oggetto, lo si sceglie in un'immagine come nella Cella 13:

    spot = preview.pick_point(shown, info, view=50, x=200, y=150)
    preview.free_view(shown, info, focus=spot)

Le funzioni non modificano gli splat che ricevono.
"""

import copy
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.scene.cameras import Camera

PIPE = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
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
