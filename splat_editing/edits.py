"""Modifiche locali a uno splat addestrato."""

from copy import deepcopy
import math
from typing import NamedTuple
import warnings

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
import torch

from gaussian_splatting.utils.sh_utils import RGB2SH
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
    """Restituisce una copia dello splat con la zona selezionata coperta da una vernice RGB in [0, 1].

    Il colore è assoluto, non relativo alla plastica sotto: nelle macchie del test set di MAD-Sim la stessa vernice
    ha lo stesso colore su pezzi grigi e neri (il rosso, per esempio, è circa (0.61, 0.20, 0.18) ovunque).
    """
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
def apply_missing(splat, selected):
    """Nasconde le gaussiane selezionate su una copia dello splat."""
    if not selected.any():
        raise ValueError("La parte da rimuovere non contiene gaussiane.")
    edited = deepcopy(splat)
    # Il modello memorizza il logit dell'opacità: sigmoid(-inf) = 0.
    edited._opacity[selected] = -torch.inf
    return edited


@torch.no_grad()
def select_sphere(splat, center, radius, reach=2.0):
    """Seleziona le gaussiane che entrano nella sfera, non solo quelle con il centro dentro.

    Una gaussiana entra se il centro dista meno di radius + reach * (scala massima): con reach=2 conta
    l'ellissoide a 2 deviazioni standard. Sullo splat della baseline le gaussiane allungate di un pezzo
    possono avere il centro appena fuori dalla sfera: lasciate al loro posto, dopo la rimozione resta
    un'ombra del pezzo. L'allungamento si limita a `radius`, perché poche gaussiane enormi non portino
    via parti lontane. Con reach=0 è la sfera dei soli centri.
    """
    xyz = splat.get_xyz
    center = torch.as_tensor(center, dtype=xyz.dtype, device=xyz.device)
    extent = (reach * splat.get_scaling.max(dim=1).values).clamp(max=radius)
    return torch.linalg.vector_norm(xyz - center, dim=1) < radius + extent


@torch.no_grad()
def cut_at_face(splat, selected, face_point, piece_point, radius=0.03, gap=0.003, min_opacity=0.5):
    """Restringe la selezione a ciò che sta dal lato del pezzo rispetto alla faccia su cui il pezzo è appoggiato.

    La faccia è il piano dei centri delle gaussiane opache entro `radius` da `face_point` (PCA, come in
    surface_frame); il lato è quello in cui si trova `piece_point`. Restano escluse le gaussiane entro `gap`
    dal piano, cioè lo strato della faccia stessa. Così un pezzo si toglie con bordi dritti lungo la faccia e
    il buco è piano, come vuole apply_missing_capped; una sfera più grande del pezzo, da sola, intaglia anche
    il corpo. `face_point` va preso sulla faccia, un po' lontano dal pezzo, perché il piano non includa i
    suoi fianchi.
    """
    xyz = splat.get_xyz
    face_point = torch.as_tensor(face_point, dtype=xyz.dtype, device=xyz.device)
    piece_point = torch.as_tensor(piece_point, dtype=xyz.dtype, device=xyz.device)
    # Sullo splat della baseline le gaussiane sono grandi e distanti fra loro: se entro `radius` se ne
    # trovano meno di 20, il raggio si raddoppia (fino a 4 volte).
    opaque = splat.get_opacity[:, 0] >= min_opacity
    distance = torch.linalg.vector_norm(xyz - face_point, dim=1)
    limit = 4 * radius
    while (opaque & (distance <= radius)).sum() < 20 and radius < limit:
        radius *= 2
    near = opaque & (distance <= radius)
    if near.sum() < 20:
        raise ValueError("Troppo poche gaussiane attorno al punto della faccia: sceglilo sulla superficie dell'oggetto.")
    points = xyz[near]
    center = points.mean(dim=0)
    eigenvalues, eigenvectors = torch.linalg.eigh((points - center).T @ (points - center) / len(points))
    normal = eigenvectors[:, 0]
    planarity = (eigenvalues[0] / eigenvalues[1]).item()
    if planarity > 0.1:
        warnings.warn(f"Attorno al punto della faccia la superficie non è piana (planarità {planarity:.2f}): "
                      "sceglilo al centro di una faccia, lontano da spigoli e dal pezzo.")
    side = torch.sign((piece_point - center) @ normal)
    if side == 0:
        raise ValueError("Il pezzo sta sul piano della faccia: scegli un punto sul pezzo che sporge.")
    kept = selected & (((xyz - center) @ normal) * side > gap)
    if not kept.any():
        raise ValueError("Dal lato del pezzo non resta nulla da togliere: controlla i due punti scelti.")
    return kept


@torch.no_grad()
def apply_missing_capped(splat, selected, spacing=0.003, contact=0.01, thickness=0.0008, min_opacity=0.5,
                         color="average"):
    """Come apply_missing, ma chiude il buco con un "coperchio" piatto, così non si vede attraverso l'oggetto.

    Lo splat contiene solo le superfici viste dalle camere: dove il pezzo tolto toccava il resto dell'oggetto
    non c'è nulla, e dopo la rimozione si vede dentro. I pezzi LEGO si appoggiano su facce piane, quindi il
    coperchio è un piano:

    1. bordo: le gaussiane opache rimaste entro `contact` dal pezzo tolto (la superficie attorno al buco);
    2. piano: centro e normale dei centri del bordo (PCA, come in surface_frame);
    3. impronta: le gaussiane del pezzo tolto entro `contact` dal piano, proiettate sul piano (la sezione
       con cui il pezzo toccava l'oggetto);
    4. coperchio: una griglia di passo `spacing` dentro il contorno dell'impronta (mai nel vuoto fra due parti
       separate), allargata di 1.5 passi per sovrapporsi al bordo, con una gaussiana piatta (spessore `thickness`) per punto, opacità 0.99. Con color="average"
       tutte le gaussiane hanno il colore mediano del bordo (un grigio uniforme: copiare la gaussiana più
       vicina dava un coperchio a chiazze, con un anello visibile); con color="nearest" quello della
       gaussiana del bordo più vicina;
    5. pulizia: si nascondono le gaussiane rimaste a ridosso del coperchio, che altrimenti lo macchiano.

    Pensato per pezzi che sporgono e si appoggiano su una faccia piana. Se il bordo non è piano (pezzo
    incastrato fra due facce) il coperchio può sporgere: si avvisa con un warning. Si avvisa anche se il taglio
    non è una sezione unica e piena (più parti tagliate insieme, oppure contorno aperto).
    """
    if not selected.any():
        raise ValueError("La parte da rimuovere non contiene gaussiane.")
    xyz = splat.get_xyz
    opaque = splat.get_opacity[:, 0] >= min_opacity
    removed = xyz[selected & opaque]
    if not len(removed):
        raise ValueError("La parte da rimuovere non contiene gaussiane opache.")

    # 1. Bordo: si cercano solo le gaussiane nella scatola del pezzo allargata, per velocità. Sullo splat della
    # baseline le gaussiane sono grandi e distanti fra loro: se entro `contact` se ne trovano meno di 20,
    # la distanza si raddoppia (fino a 8 volte).
    reach = 8 * contact
    low, high = removed.min(dim=0).values - reach, removed.max(dim=0).values + reach
    nearby = (~selected & opaque & ((xyz >= low) & (xyz <= high)).all(dim=1)).nonzero(as_tuple=True)[0]
    if not len(nearby):
        raise ValueError("Attorno alla parte rimossa non c'è altra superficie: non serve un coperchio.")
    gap = torch.cat([torch.cdist(chunk, removed).min(dim=1).values for chunk in xyz[nearby].split(1024)])
    while (gap <= contact).sum() < 20 and contact < reach:
        contact *= 2
    rim = nearby[gap <= contact]
    if len(rim) < 20:
        raise ValueError("Troppo poche gaussiane attorno al buco per stimare il piano del coperchio.")

    # 2. Piano del bordo.
    points = xyz[rim]
    center = points.mean(dim=0)
    eigenvalues, eigenvectors = torch.linalg.eigh((points - center).T @ (points - center) / len(points))
    normal = eigenvectors[:, 0]
    planarity = (eigenvalues[0] / eigenvalues[1]).item()
    if planarity > 0.1:
        warnings.warn(f"Il bordo del buco non è piano (planarità {planarity:.2f}): il coperchio può sporgere.")
    # Il coperchio va a filo del taglio, non a metà del bordo: così le gaussiane rimaste gli stanno dietro.
    if (removed.mean(dim=0) - center) @ normal < 0:
        normal = -normal
    center = center + ((points - center) @ normal).quantile(0.95).clamp(max=contact) * normal
    helper = normal.new_tensor((1.0, 0.0, 0.0)) if normal[0].abs() < 0.9 else normal.new_tensor((0.0, 1.0, 0.0))
    first = torch.linalg.cross(normal, helper)
    first = first / first.norm()
    second = torch.linalg.cross(normal, first)

    # 3. Impronta del pezzo sul piano.
    relative = removed - center
    footprint = relative[(relative @ normal).abs() <= contact]
    if not len(footprint):
        raise ValueError("Il pezzo rimosso non tocca il piano del bordo: il coperchio non avrebbe impronta.")
    footprint = torch.stack((footprint @ first, footprint @ second), dim=1)

    # 4. Griglia sull'impronta. I centri vicini fra loro (entro `contact`) si uniscono in un contorno, se ne riempie
    # l'interno e si torna indietro fino a un piccolo margine, che si sovrappone al bordo.
    margin = 1.5 * spacing
    low2, high2 = footprint.min(dim=0).values - contact - 2 * spacing, footprint.max(dim=0).values + contact + 2 * spacing
    grid_u = torch.arange(low2[0].item(), high2[0].item() + spacing, spacing, device=xyz.device, dtype=xyz.dtype)
    grid_v = torch.arange(low2[1].item(), high2[1].item() + spacing, spacing, device=xyz.device, dtype=xyz.dtype)
    grid = torch.cartesian_prod(grid_u, grid_v)
    near = torch.cat([torch.cdist(chunk, footprint).min(dim=1).values <= contact for chunk in grid.split(1024)])
    # Il contorno si liscia prima di riempirlo: le piccole tacche lascerebbero fessure fra coperchio e parete.
    # Si aggiunge un bordo vuoto, altrimenti la chiusura mangerebbe il contorno vicino ai lati della griglia.
    radius = round(contact / spacing)
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    outline = np.pad(near.reshape(len(grid_u), len(grid_v)).cpu().numpy(), radius)
    outline = ndimage.binary_closing(outline, structure=x * x + y * y <= radius * radius)[radius:-radius, radius:-radius]
    filled = ndimage.binary_fill_holes(outline)
    depth = ndimage.distance_transform_edt(filled) * spacing - contact  # distanza dal contorno, positiva all'interno
    inside = depth >= -margin
    # Un contorno aperto non si riempie e resta quasi senza area: rispetto all'inviluppo convesso vale vicino a 0.
    # Le sezioni a L, T o H dei mattoncini sono piene ma restano molto sotto 1 per gli angoli, quindi il limite è basso.
    try:
        solid = (depth >= 0).sum() * spacing**2 / ConvexHull(footprint.cpu().numpy()).volume  # in 2D volume è l'area
    except (QhullError, ValueError):
        solid = 0.0
    if solid < 0.25:
        warnings.warn(f"Il taglio non è una sezione piena (pienezza {solid:.2f}): il coperchio può non chiudere il buco.")
    # Si contano solo le sezioni vere: una gaussiana isolata vicino al taglio lascia un puntino, che non conta.
    parts, count = ndimage.label(depth >= 0)
    areas = np.bincount(parts.ravel())[1:]
    sections = int((areas >= 0.05 * areas.sum()).sum()) if count else 0
    if sections > 1:
        warnings.warn(f"Il taglio è diviso in {sections} sezioni separate: il coperchio non può chiuderle insieme.")
    grid = grid[torch.as_tensor(inside.ravel(), device=xyz.device)]
    centers = center + grid[:, :1] * first + grid[:, 1:] * second

    if color == "average":
        # Mediana e non media: una gaussiana del bordo di colore anomalo non cambia il coperchio.
        dc = splat._features_dc[rim].median(dim=0, keepdim=True).values.expand(len(centers), -1, -1)
        rest = splat._features_rest[rim].median(dim=0, keepdim=True).values.expand(len(centers), -1, -1)
    elif color == "nearest":
        nearest = rim[torch.cat([torch.cdist(chunk, points).argmin(dim=1) for chunk in centers.split(1024)])]
        dc, rest = splat._features_dc[nearest], splat._features_rest[nearest]
    else:
        raise ValueError(f"Colore del coperchio sconosciuto: {color}. Disponibili: average, nearest.")

    # 5. Gaussiane rimaste a ridosso del coperchio: davanti si tolgono tutte, dietro solo quelle lontane dal suo
    # contorno, dove ci sono le pareti dell'oggetto.
    # Qui contano tutte, anche le quasi trasparenti.
    leftover = (~selected & ((xyz >= low) & (xyz <= high)).all(dim=1)
                & (((xyz - center) @ normal).abs() <= 2 * contact)).nonzero(as_tuple=True)[0]
    flat = torch.stack(((xyz[leftover] - center) @ first, (xyz[leftover] - center) @ second), dim=1)
    cell = ((flat - low2) / spacing).round().long().cpu().numpy()
    on_grid = ((cell >= 0) & (cell < np.array(depth.shape))).all(axis=1)
    cell = cell.clip(0, np.array(depth.shape) - 1)
    in_front = ((xyz[leftover] - center) @ normal > 0).cpu().numpy()
    limit = np.where(in_front, -margin, contact / 2)
    hidden = selected.clone()
    hidden[leftover[torch.as_tensor(on_grid & (depth[cell[:, 0], cell[:, 1]] > limit), device=xyz.device)]] = True

    rotation = matrix_to_quaternion(torch.stack((first, second, normal), dim=1))
    scale = xyz.new_tensor((0.7 * spacing, 0.7 * spacing, thickness))
    lid = {
        "_xyz": centers,
        "_features_dc": dc,
        "_features_rest": rest,
        # Il PLY memorizza il logit dell'opacità e il logaritmo della scala.
        "_opacity": xyz.new_full((len(centers), 1), math.log(0.99 / 0.01)),
        "_rotation": rotation.expand(len(centers), 4),
        "_scaling": scale.log().expand(len(centers), 3),
    }
    return _append_gaussians(apply_missing(splat, hidden), lid)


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
def apply_lamella(splat, selected, base_start, base_end, tip, thickness, rows=8):
    """Aggiunge una lamella triangolare ancorata al segmento tra base_start e base_end.

    La lamella è fatta di `rows` file di gaussiane piatte, da `rows` alla base a una in punta: più file
    rendono i bordi più netti (le punte delle frange ne usano 12, perché sono piccole).
    """
    xyz = splat.get_xyz
    vertices = [torch.as_tensor(v, dtype=xyz.dtype, device=xyz.device) for v in (base_start, base_end, tip)]
    if any(v.shape != (3,) or not v.isfinite().all() for v in vertices):
        raise ValueError("I tre vertici della lamella devono avere coordinate 3D finite.")
    if not math.isfinite(thickness) or thickness <= 0:
        raise ValueError("Lo spessore della lamella deve essere positivo e finito.")
    if rows < 2:
        raise ValueError("La lamella deve avere almeno due file di gaussiane.")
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

    height = torch.dot(tip - start, across)
    spacing = torch.stack((edge.norm(), height)) / (rows - 1)
    base_scale = torch.cat((0.8 * spacing, xyz.new_tensor([thickness])))
    centers, scales = [], []
    for row in range(rows):
        fraction = row / (rows - 1)
        left = torch.lerp(start, tip, fraction)
        right = torch.lerp(end, tip, fraction)
        count = rows - row  # `rows` gaussiane alla base, una in punta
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


def _rotate(vector, axis, degrees):
    """Ruota `vector` attorno all'asse unitario `axis` (formula di Rodrigues)."""
    angle = math.radians(degrees)
    return (vector * math.cos(angle) + torch.linalg.cross(axis, vector) * math.sin(angle)
            + axis * (axis @ vector) * (1 - math.cos(angle)))


def _march(start, direction, opaque, step=0.003, reach=0.6, support=0.006):
    """Ultimo punto con superficie (una gaussiana opaca entro `support`) camminando da `start`.

    Restituisce None se la superficie non finisce entro `reach`.
    """
    probes = start + torch.arange(step, reach, step, device=start.device)[:, None] * direction
    covered = torch.cat([torch.cdist(chunk, opaque).min(dim=1).values <= support for chunk in probes.split(256)])
    gaps = (~covered).nonzero()
    if not len(gaps):
        return None
    first_gap = int(gaps[0])
    return start if first_gap == 0 else probes[first_gap - 1]


@torch.no_grad()
def find_edge(splat, frame, direction, spread=12, straightness=0.003, clearance=0.05, inset=0.004):
    """Spigolo dritto della faccia di `frame`, cercato camminando nel piano lungo `direction`.

    Restituisce (inizio, fine, uscita) oppure None. Inizio e fine sono gli estremi dello spigolo, appena
    `inset` dentro la faccia; uscita è la direzione nel piano che va fuori dal pezzo. Si scartano i bordi
    curvi (i bordi trovati a +-`spread` gradi devono essere allineati entro `straightness`) e gli angoli
    concavi (oltre lo spigolo non devono esserci gaussiane per `clearance`), dove una bava non sporgerebbe.
    """
    opaque = splat.get_xyz[splat.get_opacity[:, 0] >= 0.5]
    normal = frame.normal
    direction = torch.as_tensor(direction, dtype=normal.dtype, device=normal.device)
    direction = direction - (direction @ normal) * normal
    direction = direction / direction.norm()
    edge = _march(frame.center, direction, opaque)
    left = _march(frame.center, _rotate(direction, normal, -spread), opaque)
    right = _march(frame.center, _rotate(direction, normal, spread), opaque)
    if edge is None or left is None or right is None or torch.linalg.vector_norm(right - left) < 1e-3:
        return None
    along = (right - left) / torch.linalg.vector_norm(right - left)
    if torch.linalg.vector_norm((edge - left) - ((edge - left) @ along) * along) > straightness:
        return None
    along = along - (along @ normal) * normal
    along = along / along.norm()
    outward = torch.linalg.cross(along, normal)
    outward = outward if outward @ direction > 0 else -outward
    distances = torch.linspace(0.008, clearance, 12, device=normal.device)[:, None]
    beyond = torch.cat([edge + distances * outward + lift * normal for lift in (-0.01, 0.0, 0.01)])
    if (torch.cdist(beyond, opaque).min(dim=1).values <= 0.006).any():
        return None
    root = edge - outward * inset
    start, end = _march(root, -along, opaque), _march(root, along, opaque)
    return None if start is None or end is None else (start, end, outward)


@torch.no_grad()
def apply_fringe(splat, start, end, outward, normal, fringe, thickness=0.0016, rows=12):
    """Aggiunge una bava a frangia lungo lo spigolo fra `start` e `end`, come le bave del test set di MAD-Sim.

    `fringe` contiene: "offset" e "cover", inizio e lunghezza del tratto coperto (distanze da `start`);
    "band", larghezza della striscia di base oppure None; "spikes", punte con "at" (distanza da `start`),
    "width", "length" e gli angoli "tilt" (fuori dal piano della faccia) e "yaw" (nel piano). Ogni punta e
    la striscia (due triangoli) sono lamelle dello stesso materiale dello spigolo.
    """
    length = torch.linalg.vector_norm(end - start)
    along = (end - start) / length
    near_edge = torch.linalg.vector_norm(splat.get_xyz - (start + end) / 2, dim=1) <= length / 2 + 0.03
    donors = near_edge & (splat.get_opacity[:, 0] >= 0.5)
    if not donors.any():
        raise ValueError("Attorno allo spigolo non ci sono gaussiane da cui prendere il colore.")
    original_count = len(donors)

    def add(edited, a, b, tip):
        # Le gaussiane aggiunte in precedenza non fanno da donatrici: il colore viene sempre dal pezzo.
        selected = torch.cat((donors, donors.new_zeros(len(edited.get_xyz) - original_count)))
        return apply_lamella(edited, selected, a, b, tip, thickness, rows)

    edited, root = splat, start
    if fringe["band"] is not None:
        a = start + along * fringe["offset"]
        b = start + along * (fringe["offset"] + fringe["cover"])
        a_out, b_out = a + outward * fringe["band"], b + outward * fringe["band"]
        edited = add(add(edited, a, b, a_out), a_out, b_out, b)
        root = start + outward * fringe["band"]  # le punte escono dal bordo esterno della striscia
    for spike in fringe["spikes"]:
        base = root + along * spike["at"]
        tip_direction = _rotate(_rotate(outward, normal, spike["yaw"]), along, spike["tilt"])
        half = along * spike["width"] / 2
        edited = add(edited, base - half, base + half, base + tip_direction * spike["length"])
    return edited
