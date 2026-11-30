"""Modifiche locali a uno splat addestrato."""

from copy import deepcopy
import math
from typing import NamedTuple

import torch

from gaussian_splatting.utils.sh_utils import RGB2SH, SH2RGB
from utils_pose_est import matrix_to_quaternion


@torch.no_grad()
def select_patch(splat, center, radius):
    """Seleziona le gaussiane con il centro entro il raggio dato, in unità della scena."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Il raggio deve essere positivo e finito.")
    xyz = splat.get_xyz
    center = xyz.new_tensor(center)
    if center.shape != (3,) or not center.isfinite().all():
        raise ValueError("Il centro deve contenere tre coordinate finite.")
    selected = torch.linalg.vector_norm(xyz - center, dim=1) <= radius
    if not selected.any():
        raise ValueError("La zona scelta non contiene centri di gaussiane.")
    return selected


@torch.no_grad()
def apply_stain(splat, selected, color):
    """Restituisce una copia dello splat con la zona selezionata colorata in RGB [0, 1]."""
    rgb = splat.get_xyz.new_tensor(color)
    if rgb.shape != (3,) or not ((rgb >= 0) & (rgb <= 1)).all():
        raise ValueError("Il colore deve avere tre componenti RGB fra 0 e 1.")
    stained = deepcopy(splat)
    stained._features_dc[selected, 0, :] = RGB2SH(rgb)
    # Un colore uniforme è indipendente dalla direzione di osservazione.
    # Per gli splat della baseline (grado 0) questo tensore è già vuoto.
    stained._features_rest[selected] = 0
    return stained


class SurfaceFrame(NamedTuple):
    """Superficie locale stimata da surface_frame."""
    center: torch.Tensor  # punto sulla superficie (media dei centri delle gaussiane opache vicine)
    normal: torch.Tensor  # normale unitaria, rivolta verso l'esterno del pezzo
    planarity: float      # varianza minima / intermedia: circa 0 su una faccia piana, verso 1 su spigoli
    outside: int          # gaussiane trovate dal lato esterno lungo la normale (0 = vista libera)
    inside: int           # gaussiane trovate dal lato interno


@torch.no_grad()
def surface_frame(splat, point, radius=0.03, min_opacity=0.5, tube_radius=0.02, skip=0.015, reach=1.5):
    """Stima piano e verso esterno della superficie attorno a un punto, in unità della scena.

    Il piano viene dai centri delle gaussiane opache entro `radius`: la normale è la direzione di varianza
    minima (PCA). Il verso si sceglie con un tubo sottile lungo la normale: dalla parte esterna non si
    incontra nulla fino alla camera, da quella interna si incontra il resto del pezzo. Le gaussiane entro
    `skip` dal piano appartengono allo strato di superficie e non contano. Il criterio dei pochi vicini
    ("lato con meno gaussiane entro pochi millimetri") non basta: lo strato di superficie dello splat fine
    ha uno spessore di circa 0.005 e nelle prove ha girato la normale verso l'interno.
    """
    xyz = splat.get_xyz
    # as_tensor accetta sia tuple sia tensori (per esempio il centro restituito da un'altra stima).
    point = torch.as_tensor(point, dtype=xyz.dtype, device=xyz.device)
    if point.shape != (3,) or not point.isfinite().all():
        raise ValueError("Il punto deve contenere tre coordinate finite.")
    opacity = splat.get_opacity[:, 0]
    near = (opacity >= min_opacity) & (torch.linalg.vector_norm(xyz - point, dim=1) <= radius)
    if near.sum() < 20:
        raise ValueError("Troppo poche gaussiane opache attorno al punto per stimare la superficie.")
    points = xyz[near]
    center = points.mean(dim=0)
    eigenvalues, eigenvectors = torch.linalg.eigh((points - center).T @ (points - center) / len(points))
    normal = eigenvectors[:, 0]

    # Anche le gaussiane semitrasparenti occupano spazio: si contano quelle con opacità almeno 0.3.
    relative = xyz[opacity >= 0.3] - center
    along = relative @ normal
    in_tube = torch.linalg.vector_norm(relative - along[:, None] * normal, dim=1) < tube_radius
    ahead = (in_tube & (along > skip) & (along < reach)).sum().item()
    behind = (in_tube & (along < -skip) & (along > -reach)).sum().item()
    if ahead == behind:
        raise ValueError("Non si capisce da che parte sia l'esterno del pezzo in questo punto.")
    if ahead > behind:
        normal, ahead, behind = -normal, behind, ahead
    return SurfaceFrame(center, normal, (eigenvalues[0] / eigenvalues[1]).item(), ahead, behind)


@torch.no_grad()
def select_stain(splat, center, normal, radius, elongation=1.0, angle=0.0, waves=()):
    """Seleziona le gaussiane dentro la forma di una macchia appoggiata alla superficie.

    La forma è un ellissoide centrato in `center`. Nel piano tangente ha semiassi radius * sqrt(elongation)
    e radius / sqrt(elongation), cioè la stessa area di un cerchio di raggio `radius`, con l'asse lungo
    ruotato di `angle` radianti; lungo la normale ha semiasse `radius`, una tolleranza che segue anche
    superfici non perfettamente piane (una lastra sottile attorno al piano stimato lasciava buchi nella
    macchia). Il contorno è deformato da onde: per ogni (k, ampiezza, fase) il bordo nella direzione theta
    viene moltiplicato per 1 + ampiezza * cos(k * theta + fase), così le macchie non sono tutte ovali.
    """
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Il raggio deve essere positivo e finito.")
    if not math.isfinite(elongation) or elongation < 1:
        raise ValueError("L'allungamento è il rapporto fra i semiassi e deve essere almeno 1.")
    waves = [(int(k), float(amplitude), float(phase)) for k, amplitude, phase in waves]
    if sum(abs(amplitude) for _, amplitude, _ in waves) >= 1:
        raise ValueError("La somma delle ampiezze delle onde deve restare sotto 1, altrimenti il contorno si ripiega.")
    xyz = splat.get_xyz
    center = torch.as_tensor(center, dtype=xyz.dtype, device=xyz.device)
    normal = torch.as_tensor(normal, dtype=xyz.dtype, device=xyz.device)
    if center.shape != (3,) or not center.isfinite().all():
        raise ValueError("Il centro deve contenere tre coordinate finite.")
    if normal.shape != (3,) or not normal.isfinite().all() or normal.norm() == 0:
        raise ValueError("La normale deve essere un vettore 3D finito e non nullo.")
    normal = normal / normal.norm()

    # Due assi nel piano tangente, poi l'asse lungo dell'ellisse ruotato di `angle`.
    helper = normal.new_tensor((1.0, 0.0, 0.0)) if normal[0].abs() < 0.9 else normal.new_tensor((0.0, 1.0, 0.0))
    first = torch.linalg.cross(normal, helper)
    first = first / first.norm()
    second = torch.linalg.cross(normal, first)
    long_axis = math.cos(angle) * first + math.sin(angle) * second
    short_axis = torch.linalg.cross(normal, long_axis)

    relative = xyz - center
    u, v, t = relative @ long_axis, relative @ short_axis, relative @ normal
    stretch = math.sqrt(elongation)
    # Angolo nel sistema in cui l'ellisse diventa un cerchio: le onde seguono il contorno senza deformarsi.
    theta = torch.atan2(v * stretch, u / stretch)
    boundary = torch.ones_like(theta)
    for k, amplitude, phase in waves:
        boundary = boundary + amplitude * torch.cos(k * theta + phase)
    distance = torch.sqrt((u / (radius * stretch)) ** 2 + (v * stretch / radius) ** 2 + (t / radius) ** 2)
    selected = distance <= boundary
    if not selected.any():
        raise ValueError("La forma della macchia non contiene centri di gaussiane.")
    return selected


@torch.no_grad()
def apply_tint(splat, selected, tint):
    """Restituisce una copia dello splat con il colore della zona selezionata moltiplicato per una tinta RGB.

    Le macchie reali di MAD-Sim non sostituiscono il colore del pezzo: lo moltiplicano canale per canale
    (un canale resta circa uguale, gli altri scendono a circa 0.3), quindi la luce e il colore della
    plastica restano visibili sotto la macchia. Un colore piatto, come in apply_stain, li cancellerebbe.
    """
    tint = splat.get_xyz.new_tensor(tint)
    if tint.shape != (3,) or not ((tint >= 0) & (tint <= 1)).all():
        raise ValueError("La tinta deve avere tre componenti fra 0 e 1.")
    if not selected.any():
        raise ValueError("La zona da tingere non contiene gaussiane.")
    stained = deepcopy(splat)
    rgb = SH2RGB(splat._features_dc[selected, 0, :])
    stained._features_dc[selected, 0, :] = RGB2SH((rgb * tint).clamp(0, 1))
    # Moltiplicare il colore per la tinta in ogni direzione significa moltiplicare anche i coefficienti
    # che dipendono dalla direzione. Per gli splat di grado 0 questo tensore è vuoto.
    stained._features_rest[selected] *= tint
    return stained


@torch.no_grad()
def apply_missing(splat, selected):
    """Nasconde le gaussiane selezionate su una copia dello splat."""
    if not selected.any():
        raise ValueError("La parte da rimuovere non contiene gaussiane.")
    edited = deepcopy(splat)
    # Il modello memorizza il logit dell'opacità: sigmoid(-inf) = 0.
    edited._opacity[selected] = -torch.inf
    return edited


def _append_gaussians(splat, copies):
    edited = deepcopy(splat)
    for name, extra in copies.items():
        original = getattr(splat, name)
        values = torch.cat((original, extra), dim=0)
        setattr(edited, name, torch.nn.Parameter(values, requires_grad=original.requires_grad))
    return edited


@torch.no_grad()
def apply_burr(splat, selected, offset, base_width):
    """Aggiunge copie delle gaussiane locali lungo una piccola sporgenza, su uno splat da renderizzare."""
    xyz = splat.get_xyz
    offset = xyz.new_tensor(offset)
    if offset.shape != (3,) or not offset.isfinite().all() or not offset.any():
        raise ValueError("La direzione e la lunghezza della bava richiedono uno spostamento finito non nullo.")
    if not math.isfinite(base_width) or base_width <= 0:
        raise ValueError("Lo spessore alla base deve essere positivo e finito.")
    indices = selected.nonzero(as_tuple=True)[0]
    if not len(indices):
        raise ValueError("La base della bava non contiene gaussiane.")

    # Le gaussiane più esterne forniscono le copie più vicine alla punta.
    indices = indices[(xyz[indices] @ offset).argsort()]
    base = xyz[indices]
    tip = base.mean(dim=0) + offset
    count = len(indices)
    t = torch.arange(1, count + 1, device=xyz.device, dtype=xyz.dtype)[:, None] / count
    copies = {name: getattr(splat, name)[indices]
              for name in ("_features_dc", "_features_rest", "_opacity", "_rotation")}
    copies["_xyz"] = torch.lerp(base, tip, t)
    # Le gaussiane della superficie possono essere quasi piatte: diamo volume
    # alle copie e ne riduciamo le scale fino a metà in punta. Il PLY usa log-scale.
    copies["_scaling"] = (splat.get_scaling[indices].clamp_min(base_width) * (1 - 0.5 * t)).log()
    return _append_gaussians(splat, copies)


@torch.no_grad()
def apply_lamella(splat, selected, base_start, base_end, tip, thickness):
    """Aggiunge una lamella triangolare ancorata al segmento tra base_start e base_end."""
    xyz = splat.get_xyz
    vertices = xyz.new_tensor((base_start, base_end, tip))
    if vertices.shape != (3, 3) or not vertices.isfinite().all():
        raise ValueError("I tre vertici della lamella devono avere coordinate 3D finite.")
    if not math.isfinite(thickness) or thickness <= 0:
        raise ValueError("Lo spessore della lamella deve essere positivo e finito.")
    donors = selected.nonzero(as_tuple=True)[0]
    if not len(donors):
        raise ValueError("La base della lamella non contiene gaussiane donatrici.")

    start, end, tip = vertices
    edge = end - start
    normal = torch.cross(edge, tip - start, dim=0)
    double_area = normal.norm()
    if double_area <= 1e-10:
        raise ValueError("I vertici della lamella devono formare un triangolo.")
    # I due assi larghi delle gaussiane giacciono nel triangolo, il terzo ne regola lo spessore.
    along = edge / edge.norm()
    normal = normal / double_area
    across = torch.cross(normal, along, dim=0)
    rotation = matrix_to_quaternion(torch.stack((along, across, normal), dim=1))

    rows = 8
    height = torch.dot(tip - start, across)
    spacing = torch.stack((edge.norm(), height)) / (rows - 1)
    base_scale = torch.cat((0.8 * spacing, xyz.new_tensor([thickness])))
    centers, scales = [], []
    for row in range(rows):
        fraction = row / (rows - 1)
        left = torch.lerp(start, tip, fraction)
        right = torch.lerp(end, tip, fraction)
        count = rows - row  # otto gaussiane alla base, una in punta
        weights = torch.linspace(0, 1, count, device=xyz.device, dtype=xyz.dtype)[:, None]
        centers.append(torch.lerp(left, right, weights))
        scales.append((base_scale * (1 - 0.5 * fraction)).expand(count, 3))

    centers = torch.cat(centers)
    # Colore e opacità provengono dalla gaussiana donatrice più vicina.
    nearest = donors[torch.cdist(centers, xyz[donors]).argmin(dim=1)]
    copies = {name: getattr(splat, name)[nearest] for name in ("_features_dc", "_features_rest", "_opacity")}
    copies["_xyz"] = centers
    copies["_rotation"] = rotation.expand(len(centers), 4)
    copies["_scaling"] = torch.cat(scales).log()
    return _append_gaussians(splat, copies)
