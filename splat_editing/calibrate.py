"""Taratura per oggetto di macchie e bave sintetiche, con i difetti del test set di MAD-Sim come riferimento.

Per ogni oggetto, sullo splat fine e dalle viste di training, si generano difetti di prova in punti casuali (seme
fisso) e si misurano con madsim_defect_stats.measure_defect, le stesse misure del test set. Le aree si confrontano
relative alla sagoma dell'oggetto, perché le camere del test set non sono alla distanza di quelle di training.

- Macchie: si corregge il raggio finché l'area relativa mediana coincide (l'area cresce con il quadrato del
  raggio) e si sceglie l'allungamento massimo con l'allungamento mediano più vicino al test set. Le vernici sono
  quelle del test set dell'oggetto, con le loro frequenze.
- Bave: spigoli dritti trovati a caso, preferendo i lunghi (le bave del test set sono allungate). Si sceglie lo
  stile, pettine di punte o lobo dentellato, con la compattezza più vicina al test set, poi si correggono
  l'estensione lungo lo spigolo e la sporgenza finché area relativa e allungamento mediani coincidono.
  Si contano solo le viste in cui la bava sporge sulla sagoma ed è grande almeno quanto il 10° percentile del
  test set: le stesse viste che il generatore terrà.

Il risultato va in calibration/params.json, con il confronto finale fra sintetico e test set.

Esempio: python -m splat_editing.calibrate (circa 20 minuti per i quattro oggetti)
"""

import argparse
from itertools import islice
import json
import math
from pathlib import Path

import numpy as np
import torch

from gaussian_splatting.gaussian_renderer import render
from .edits import apply_fringe, apply_stain, find_edge, select_stain, surface_frame
from .generate import (BURR_FRINGE, BURR_LOBE, DATA_ROOT, STAIN_SHAPE, load_scene, render_masks, sample_fringe,
                       sample_stain)
from .madsim_defect_stats import OBJECTS, OUTPUT as MADSIM_STATS, measure_defect, percentiles

PARAMS = Path(__file__).parent / "calibration" / "params.json"
SEED = 0
VIEW_STEP = 2  # una vista di training ogni due: 105 viste
MIN_PIXELS = 5  # maschere più piccole non contano come difetto visibile

# Macchie: 10 punti della superficie, 4 forme ciascuno, misurate nelle viste che guardano la faccia
# (coseno fra normale e direzione della camera oltre 0.2; più di lato la macchia è una striscia sottile).
STAIN_POINTS, STAIN_SHAPES = 10, 4
MIN_FACING = 0.2
STAIN_ELONGATIONS = (2.0, 3.0, 4.0)

# Bave: si cercano spigoli in 8000 punti a caso. Si usano i più lunghi disponibili: 0.12 se l'oggetto ne ha
# almeno 8, altrimenti 0.09 o 0.06 (Owl è arrotondato: con 4000 tentativi ne aveva solo 5 da 0.12, con 8000 ne
# ha 12). Al massimo 16 spigoli, con 2 bave ciascuno: con una sola bava su 10 spigoli l'area mediana cambiava
# del 30% da un campione all'altro.
EDGE_LENGTHS = (0.12, 0.09, 0.06)
MIN_EDGES, MAX_EDGES, EDGE_TRIES = 8, 16, 8000
BURRS_PER_EDGE = 2
BURR_STYLES = {"pettine": BURR_FRINGE, "lobo": BURR_LOBE}

# Correzione della dimensione: ci si ferma entro il 5% dall'area mediana del test set (e per le bave entro il 10%
# dall'allungamento mediano), al massimo dopo 3 giri per le macchie e 5 per le bave, che hanno due dimensioni.
ROUNDS, BURR_ROUNDS = 3, 5
TOLERANCE, ELONGATION_TOLERANCE = 0.05, 0.10


class Scene:
    """Splat fine di un oggetto, camere di training e impostazioni di render."""

    def __init__(self, obj):
        data_dir = DATA_ROOT / obj
        frames = json.loads((data_dir / "transforms_train.json").read_text(encoding="utf-8"))["frames"]
        self.clean, self.cameras, self.pipeline, self.background = load_scene(
            DATA_ROOT / "results_baseline_windows_0" / obj, data_dir, range(0, len(frames), VIEW_STEP),
            DATA_ROOT / "results_finer_0" / obj / "point_cloud.ply")
        self.black = torch.zeros_like(self.background)

    def defect_views(self, edited, selected, views):
        """Immagine e maschera (array numpy) di ogni vista in cui il difetto copre almeno MIN_PIXELS pixel."""
        masks = render_masks(edited, selected, {view: self.cameras[view] for view in views}, self.pipeline, self.black)
        for view, mask in masks.items():
            if mask.sum() < MIN_PIXELS:
                continue
            image = render(self.cameras[view], edited, self.pipeline, self.background)["render"]
            yield image.clamp(0, 1).permute(1, 2, 0).cpu().numpy(), mask.cpu().numpy()


def surface_points(splat, seed, tries):
    """Punti a caso della superficie, su facce piane e con l'esterno libero, come SurfaceFrame."""
    xyz, opacity = splat.get_xyz, splat.get_opacity[:, 0]
    generator = torch.Generator(device=xyz.device).manual_seed(seed)
    candidates = (opacity >= 0.9).nonzero()[:, 0]
    for _ in range(tries):
        index = candidates[torch.randint(len(candidates), (1,), generator=generator, device=xyz.device)].item()
        try:
            frame = surface_frame(splat, xyz[index].tolist())
        except ValueError:
            continue
        if frame.planarity < 0.2 and frame.outside == 0 and frame.inside > 10:
            yield frame


def random_tangent(normal, rng):
    """Direzione a caso nel piano perpendicolare a `normal`."""
    helper = normal.new_tensor((1.0, 0.0, 0.0)) if normal[0].abs() < 0.9 else normal.new_tensor((0.0, 1.0, 0.0))
    first = torch.linalg.cross(normal, helper)
    first = first / first.norm()
    angle = rng.uniform(0, 2 * math.pi)
    return math.cos(angle) * first + math.sin(angle) * torch.linalg.cross(normal, first)


def find_edges(splat, seed=SEED, max_edges=MAX_EDGES):
    """Spigoli (inizio, fine, uscita, normale) e lunghezza minima scelta, preferendo gli spigoli lunghi."""
    rng = np.random.default_rng(seed)
    edges = []
    for frame in surface_points(splat, seed + 1, EDGE_TRIES):
        found = find_edge(splat, frame, random_tangent(frame.normal, rng))
        if found is not None and torch.linalg.vector_norm(found[1] - found[0]) >= EDGE_LENGTHS[-1]:
            edges.append((*found, frame.normal))
            if sum(edge_length(edge) >= EDGE_LENGTHS[0] for edge in edges) >= max_edges:
                break
    for min_length in EDGE_LENGTHS:
        chosen = [edge for edge in edges if edge_length(edge) >= min_length]
        if len(chosen) >= MIN_EDGES:
            return chosen[:max_edges], min_length
    if not edges:
        raise ValueError("nessuno spigolo dritto e libero trovato")
    return edges[:max_edges], EDGE_LENGTHS[-1]


def edge_length(edge):
    """Distanza fra inizio e fine dello spigolo."""
    return torch.linalg.vector_norm(edge[1] - edge[0]).item()


def measure_stains(scene, frames, shape, paint):
    """Misure di STAIN_SHAPES macchie casuali per punto, nelle viste che guardano la faccia."""
    rng = np.random.default_rng(SEED)
    rows = []
    for frame in frames:
        facing = [view for view, camera in scene.cameras.items()
                  if (camera.camera_center - frame.center) @ frame.normal
                  > MIN_FACING * torch.linalg.vector_norm(camera.camera_center - frame.center)]
        for _ in range(STAIN_SHAPES):
            try:
                selected = select_stain(scene.clean, frame.center, frame.normal, **sample_stain(rng, shape))
            except ValueError:  # forma troppo piccola per contenere gaussiane
                continue
            edited = apply_stain(scene.clean, selected, paint)
            rows += [measure_defect(image, mask) for image, mask in scene.defect_views(edited, selected, facing)]
    return rows


def measure_burrs(scene, edges, config, min_relative):
    """Misure di BURRS_PER_EDGE bave per spigolo, nelle viste in cui sporgono sulla sagoma e sono abbastanza grandi."""
    rows = []
    for k, edge in enumerate(edges):
        start, end, outward, normal = edge
        rng = np.random.default_rng(SEED + 100 + k)
        for _ in range(BURRS_PER_EDGE):
            fringe = sample_fringe(rng, edge_length(edge), config)
            edited = apply_fringe(scene.clean, start, end, outward, normal, fringe)
            added = slice(len(scene.clean.get_xyz), None)
            for image, mask in scene.defect_views(edited, added, scene.cameras):
                row = measure_defect(image, mask)
                if row["on_silhouette"] and row["relative_area"] >= min_relative:
                    rows.append(row)
    return rows


def summarize(rows):
    """Percentili delle misure, nel formato di madsim_defects.json."""
    if not rows:
        raise ValueError("nessuna vista misurabile: il difetto non si vede mai")
    column = lambda key: [row[key] for row in rows]
    return {"views": len(rows), "relative_area": percentiles(column("relative_area"), 6),
            "elongation": percentiles(column("elongation"), 2), "compactness": percentiles(column("compactness"), 2),
            "pieces": percentiles(column("pieces"), 1)}


def distance(value, goal):
    """Distanza relativa simmetrica: troppo grande o troppo piccolo dello stesso fattore pesano uguale."""
    return abs(math.log(value / goal))


def calibrate_stains(scene, target, log):
    """Raggio e allungamento massimo delle macchie; restituisce (forma, misure finali).

    L'allungamento misurato cambia un po' con la dimensione (le macchie piccole si vedono più di scorcio), quindi
    prima si avvicina il raggio, poi si sceglie l'allungamento, infine si rifinisce il raggio.
    """
    frames = list(islice(surface_points(scene.clean, SEED, 10 * EDGE_TRIES), STAIN_POINTS))
    paint = target["paints"][0]["color"]  # il colore non cambia la maschera: si usa la vernice più frequente
    measure = lambda shape: summarize(measure_stains(scene, frames, shape, paint))

    def fit_radius(shape, summary, rounds):
        # L'area cresce con il quadrato del raggio: si corregge con la radice del rapporto fra le aree.
        for _ in range(rounds):
            ratio = target["relative_area"]["p50"] / summary["relative_area"]["p50"]
            if abs(ratio - 1) <= TOLERANCE:
                break
            shape = {**shape, "radius": tuple(round(r * math.sqrt(ratio), 4) for r in shape["radius"])}
            summary = measure(shape)
            log(f"macchie, raggio {shape['radius'][0]:.4f}-{shape['radius'][1]:.4f}", summary)
        return shape, summary

    shape = dict(STAIN_SHAPE)
    summary = measure(shape)
    log("macchie, forma di Unicorn", summary)
    shape, summary = fit_radius(shape, summary, 1)
    trials = {shape["elongation"][1]: summary}
    for elongation in STAIN_ELONGATIONS:
        if elongation not in trials:
            trials[elongation] = measure({**shape, "elongation": (1.0, elongation)})
            log(f"macchie, allungamento fino a {elongation}", trials[elongation])
    best = min(trials, key=lambda e: distance(trials[e]["elongation"]["p50"], target["elongation"]["p50"]))
    return fit_radius({**shape, "elongation": (1.0, best)}, trials[best], ROUNDS)


def scale_burr(config, along, out):
    """Bava `along` volte più estesa lungo lo spigolo (fino a coprirlo tutto) e `out` volte più sporgente.

    Le punte restano larghe e fitte come prima: su un tratto più lungo ce ne sono di più.
    """
    return {**config, "cover": tuple(round(min(x * along, 1.0), 4) for x in config["cover"]),
            "length": tuple(round(x * out, 4) for x in config["length"]),
            "band": tuple(round(x * out, 4) for x in config["band"])}


def calibrate_burrs(scene, target, log):
    """Stile, estensione e sporgenza delle bave; restituisce (stile, configurazione, lunghezza minima, misure).

    Area e allungamento dipendono da due dimensioni: lungo lo spigolo (a) e verso l'esterno (s). L'area cresce
    circa come a * s e l'allungamento come a / s, quindi a ogni giro a cresce della radice di (rapporto delle
    aree * rapporto degli allungamenti) e s della radice di (rapporto delle aree / rapporto degli allungamenti).
    Correggere solo la sporgenza cambiava la forma: su Mallard il lobo diventava una striscia sottile. Quando la
    bava copre tutto lo spigolo, l'allungamento è limitato dalla lunghezza degli spigoli dell'oggetto.
    """
    edges, min_edge = find_edges(scene.clean)
    log(f"bave: {len(edges)} spigoli lunghi almeno {min_edge}")
    min_relative = target["relative_area"]["p10"]
    measure = lambda config: summarize(measure_burrs(scene, edges, config, min_relative))
    trials = {}
    for style, config in BURR_STYLES.items():
        trials[style] = measure(config)
        log(f"bave, stile {style}", trials[style])
    style = min(trials, key=lambda s: distance(trials[s]["compactness"]["p50"], target["compactness"]["p50"]))
    config, summary, along, out = BURR_STYLES[style], trials[style], 1.0, 1.0
    for _ in range(BURR_ROUNDS):
        area_ratio = target["relative_area"]["p50"] / summary["relative_area"]["p50"]
        shape_ratio = target["elongation"]["p50"] / summary["elongation"]["p50"]
        # Se la bava copre già tutto lo spigolo non può allungarsi: si corregge solo l'area, con la sporgenza.
        saturated = config["cover"][0] >= 1.0
        if abs(area_ratio - 1) <= TOLERANCE and (saturated or abs(shape_ratio - 1) <= ELONGATION_TOLERANCE):
            break
        if saturated:
            out *= area_ratio
        else:
            along *= math.sqrt(area_ratio * shape_ratio)
            out *= math.sqrt(area_ratio / shape_ratio)
        config = scale_burr(BURR_STYLES[style], along, out)
        summary = measure(config)
        log(f"bave {style}, lungo lo spigolo x{along:.2f}, sporgenza x{out:.2f}", summary)
    return style, config, min_edge, summary


def calibrate_object(obj, madsim):
    """Parametri tarati di un oggetto, con le misure finali accanto a quelle del test set."""
    def log(step, summary=None):
        text = f"[{obj}] {step}"
        if summary is not None:
            area = summary["relative_area"]
            text += (f": {summary['views']} viste, area relativa {area['p10'] * 1000:.1f} / {area['p50'] * 1000:.1f}"
                     f" / {area['p90'] * 1000:.1f} per mille, allungamento {summary['elongation']['p50']:.2f},"
                     f" compattezza {summary['compactness']['p50']:.2f}")
        print(text, flush=True)

    scene = Scene(obj)
    stain_shape, stain_check = calibrate_stains(scene, madsim["Stains"], log)
    style, burr_config, min_edge, burr_check = calibrate_burrs(scene, madsim["Burrs"], log)
    target = lambda category: {key: madsim[category][key]
                               for key in ("relative_area", "elongation", "compactness", "pieces")}
    return {
        "stains": {"shape": stain_shape,
                   "paints": [{key: paint[key] for key in ("name", "color", "share")}
                              for paint in madsim["Stains"]["paints"]]},
        "burrs": {"style": style, "fringe": burr_config, "min_edge": min_edge,
                  "min_relative_area": madsim["Burrs"]["relative_area"]["p10"]},
        "check": {"stains": {"madsim": target("Stains"), "synthetic": stain_check},
                  "burrs": {"madsim": target("Burrs"), "synthetic": burr_check}},
    }


def print_check(params):
    """Tabella finale: mediane del test set e dei difetti sintetici tarati."""
    print(f"\n{'':10s} {'tipo':8s} {'area relativa (per mille)':>27s} {'allungamento':>14s} {'compattezza':>13s}")
    for obj, entry in params.items():
        for category, check in entry["check"].items():
            for source, values in check.items():
                area = values["relative_area"]
                print(f"{obj:10s} {category:8s} {source:9s} {area['p10'] * 1000:5.1f} / {area['p50'] * 1000:4.1f}"
                      f" / {area['p90'] * 1000:4.1f} {values['elongation']['p50']:8.2f} {values['compactness']['p50']:13.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tara macchie e bave sintetiche sul test set di MAD-Sim.")
    parser.add_argument("-c", "--objects", nargs="+", default=OBJECTS,
                        help="oggetti da tarare (default: 02Unicorn 03Mallard 07Owl 16Cat)")
    parser.add_argument("--output", type=Path, default=PARAMS,
                        help="file JSON dei parametri (default: splat_editing/calibration/params.json)")
    args = parser.parse_args()
    if not MADSIM_STATS.is_file():
        raise FileNotFoundError(f"{MADSIM_STATS} non esiste: crealo con python -m splat_editing.madsim_defect_stats")
    madsim_stats = json.loads(MADSIM_STATS.read_text(encoding="utf-8"))
    # Gli oggetti non ritarati restano come sono nel file.
    params = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    with torch.no_grad():
        for name in args.objects:
            params[name] = calibrate_object(name, madsim_stats[name])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(params, indent=2), encoding="utf-8")
    print_check({name: params[name] for name in args.objects})
    print(f"\nParametri salvati in {args.output}")
