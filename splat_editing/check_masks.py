"""Controllo delle maschere del dataset sintetico.

Per ogni campione in test/ confronta l'immagine difettosa con il riferimento sano
della stessa vista (train/good/) e misura quanto la maschera in ground_truth/
coincide con i pixel che il difetto cambia davvero:

- "fuori maschera": quota dei pixel cambiati che la maschera etichetta come sani,
  cioè difetto visibile che un detector imparerebbe a ignorare;
- "maschera ferma": quota dei pixel della maschera identici al riferimento, cioè
  pixel etichettati come difetto che non mostrano nulla.

Le due quote tirano in direzioni opposte: allargare la maschera riduce la prima e
fa crescere la seconda. Il dataset viene solo letto; lo script scrive soltanto le
figure in qualitative/mask_check/, che a ogni esecuzione vengono sovrascritte.

Esempio: python -m splat_editing.check_masks
"""

import argparse
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from project_paths import project_path


# Soglie sulla differenza di colore, circa 5, 13 e 26 livelli su 255. Non esiste
# una soglia giusta per dire "visibile": le conclusioni devono reggere con tutte.
THRESHOLDS = (0.02, 0.05, 0.10)
# Le figure usano la soglia di mezzo: con 0.10 l'alone delle macchie sparisce
# dalla mappa anche se a occhio si vede.
FIGURE_THRESHOLD = 0.05
# generate.py chiama i campioni <variante>_view_<vista>, con la vista su tre cifre.
VIEW_PATTERN = re.compile(r"_view_(\d{3})$")

# Colori delle figure.
CORRECT = (0, 170, 0)    # pixel cambiato e dentro la maschera
MISSED = (230, 0, 0)     # pixel cambiato ma fuori dalla maschera
EXTRA = (0, 80, 255)     # pixel dentro la maschera ma uguale al riferimento
CONTOUR = (255, 0, 255)  # contorno della maschera sull'immagine difettosa


def read_rgb(path):
    """Legge un PNG come array float32 HxWx3 con valori in [0, 1]."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255


def read_mask(path):
    """Legge una maschera salvata da generate.py (pixel a 0 o 255) come array booleano HxW."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def find_samples(dataset):
    """Abbina a ogni immagine in test/ la sua maschera e il riferimento della stessa vista.

    Restituisce tuple (categoria, nome, immagine, maschera, riferimento). Le viste
    occluse, in qualitative/, non hanno maschera nel dataset e non vengono lette.
    """
    samples = []
    for image in sorted((dataset / "test").glob("*/*.png")):
        category, name = image.parent.name, image.stem
        match = VIEW_PATTERN.search(name)
        if match is None:
            raise ValueError(f"{image}: il nome non termina con _view_XXX, non so quale riferimento usare.")
        mask = dataset / "ground_truth" / category / f"{name}_mask.png"
        reference = dataset / "train" / "good" / f"view_{match.group(1)}.png"
        for path in (mask, reference):
            if not path.is_file():
                raise FileNotFoundError(f"{path} manca per il campione {category}/{name}.")
        samples.append((category, name, image, mask, reference))
    if not samples:
        raise FileNotFoundError(f"Nessuna immagine in {dataset / 'test'}.")
    return samples


def pixel_difference(defect, reference):
    """Differenza per pixel fra due immagini RGB in [0, 1].

    Prende il massimo sui canali del valore assoluto: una macchia blu su un pezzo
    bianco cambia molto R e G e quasi nulla B, e la media annacquerebbe il cambiamento.
    """
    if defect.shape != reference.shape:
        raise ValueError(f"Immagine {defect.shape} e riferimento {reference.shape} hanno forme diverse.")
    return np.abs(defect - reference).max(axis=2)


def _fraction(part, total):
    """Quota part/total; NaN se total è zero, così non si confonde con uno 0% vero."""
    return part / total if total else math.nan


def mask_agreement(defect, reference, mask, threshold):
    """Confronta una maschera con i pixel che cambiano più della soglia.

    Lavora su immagini già in memoria: la stessa misura vale per le maschere lette
    da disco e per quelle calcolate al volo da una mappa di copertura.
    """
    difference = pixel_difference(defect, reference)
    if mask.shape != difference.shape:
        raise ValueError(f"Maschera {mask.shape} e immagine {difference.shape} hanno forme diverse.")
    changed = difference > threshold
    outside = difference[~mask]
    return {
        "area": int(mask.sum()),
        "changed": int(changed.sum()),
        "missed": _fraction(int((changed & ~mask).sum()), int(changed.sum())),
        "extra": _fraction(int((mask & ~changed).sum()), int(mask.sum())),
        "max_outside": float(outside.max()) if outside.size else 0.0,
    }


def _dilate(mask, iterations):
    """Dilatazione binaria con vicinato 3x3, fatta con numpy per non aggiungere dipendenze."""
    height, width = mask.shape
    grown = mask
    for _ in range(iterations):
        padded = np.pad(grown, 1)
        grown = np.zeros_like(mask)
        for dy in range(3):
            for dx in range(3):
                grown |= padded[dy:dy + height, dx:dx + width]
    return grown


def zoom_box(region, margin=24, min_size=64):
    """Riquadro quadrato (left, top, right, bottom) attorno alla regione, con un margine.

    Se la regione è vuota restituisce l'immagine intera.
    """
    height, width = region.shape
    rows, cols = np.nonzero(region)
    if not len(rows):
        return 0, 0, width, height
    span = max(rows.max() - rows.min(), cols.max() - cols.min()) + 1
    size = int(min(max(span + 2 * margin, min_size), height, width))
    top = int(np.clip((rows.min() + rows.max()) // 2 - size // 2, 0, height - size))
    left = int(np.clip((cols.min() + cols.max()) // 2 - size // 2, 0, width - size))
    return left, top, left + size, top + size


def label_font(size=22):
    """Font leggibile per le etichette (Windows o Linux), con ripiego su quello di PIL."""
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def to_image(array):
    """Converte un array HxWx3 in [0, 1] in un'immagine PIL a 8 bit."""
    return Image.fromarray((np.clip(array, 0, 1) * 255).round().astype(np.uint8))


def error_map(defect, mask, changed):
    """Mappa a colori del confronto: verde ok, rosso cambiato fuori maschera, blu maschera ferma.

    Sotto i colori resta il pezzo in grigio chiaro, per capire dove cadono gli errori.
    """
    gray = defect.mean(axis=2, keepdims=True)
    colored = np.repeat(0.55 + 0.45 * gray, 3, axis=2)
    colored[changed & mask] = np.array(CORRECT) / 255
    colored[changed & ~mask] = np.array(MISSED) / 255
    colored[mask & ~changed] = np.array(EXTRA) / 255
    return colored


def save_figure(path, defect, reference, mask, threshold):
    """Salva riferimento, immagine con il contorno della maschera e mappa degli errori.

    La seconda riga ripete i tre pannelli ingranditi attorno al difetto, perché
    le bave occupano poche centinaia di pixel su 800x800.
    """
    changed = pixel_difference(defect, reference) > threshold

    # Il contorno sta appena fuori dalla maschera, così non copre i pixel del difetto.
    outlined = defect.copy()
    outlined[_dilate(mask, 2) & ~mask] = np.array(CONTOUR) / 255

    panels = [to_image(reference), to_image(outlined), to_image(error_map(defect, mask, changed))]
    labels = [
        "riferimento",
        "difettosa + contorno della maschera",
        f"soglia {threshold:.2f}: verde ok, rosso fuori maschera, blu maschera ferma",
    ]
    box = zoom_box(mask | changed)
    # NEAREST lascia i pixel netti: serve vedere esattamente dove passa il bordo.
    zoomed = [panel.crop(box).resize(panel.size, Image.NEAREST) for panel in panels]
    zoom_labels = [f"ingrandimento x{panels[0].width / (box[2] - box[0]):.1f}", "", ""]

    font = label_font()
    header = 36
    width, height = panels[0].size
    figure = Image.new("RGB", (3 * width, 2 * (height + header)), "white")
    draw = ImageDraw.Draw(figure)
    for row, (row_panels, row_labels) in enumerate(((panels, labels), (zoomed, zoom_labels))):
        top = row * (height + header)
        for column, (panel, label) in enumerate(zip(row_panels, row_labels)):
            figure.paste(panel, (column * width, top + header))
            draw.text((column * width + 8, top + 6), label, fill="black", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.save(path)


def check_masks(dataset, thresholds, figure_threshold):
    """Misura ogni campione del dataset, salva le figure e restituisce una riga per campione."""
    figures = dataset / "qualitative" / "mask_check"
    rows = []
    for category, name, image_path, mask_path, reference_path in find_samples(dataset):
        defect, reference, mask = read_rgb(image_path), read_rgb(reference_path), read_mask(mask_path)
        measures = {threshold: mask_agreement(defect, reference, mask, threshold) for threshold in thresholds}
        rows.append((category, name, measures))
        save_figure(figures / category / f"{name}.png", defect, reference, mask, figure_threshold)
    return rows


def format_percent(value):
    """Quota come percentuale intera; '-' se non è definita."""
    return "-" if math.isnan(value) else f"{value:.0%}"


def format_span(values):
    """Intervallo minimo-massimo di una lista di quote, ignorando quelle non definite."""
    values = [value for value in values if not math.isnan(value)]
    return f"{min(values):.0%}-{max(values):.0%}" if values else "-"


def print_report(rows, thresholds):
    """Stampa una riga per campione e, per categoria, l'intervallo delle due quote."""
    name_width = max(len(f"{category}/{name}") for category, name, _ in rows) + 2
    block = 6 * len(thresholds)
    columns = "".join(f"{threshold:>6.2f}" for threshold in thresholds)
    print(f"{'':{name_width + 6}s}{'fuori maschera':>{block}s}  {'maschera ferma':>{block}s}")
    print(f"{'campione':{name_width}s}{'area':>6s}{columns}  {columns}  max fuori")
    for category, name, measures in rows:
        first = measures[thresholds[0]]
        missed = "".join(f"{format_percent(measures[t]['missed']):>6s}" for t in thresholds)
        extra = "".join(f"{format_percent(measures[t]['extra']):>6s}" for t in thresholds)
        print(f"{category + '/' + name:{name_width}s}{first['area']:6d}{missed}  {extra}  {first['max_outside']:9.3f}")

    print("\nPer categoria (minimo-massimo sui campioni):")
    for category in sorted({category for category, _, _ in rows}):
        selected = [measures for other, _, measures in rows if other == category]
        print(f"{category} ({len(selected)} campioni)")
        for t in thresholds:
            missed = format_span([measures[t]["missed"] for measures in selected])
            extra = format_span([measures[t]["extra"] for measures in selected])
            print(f"  soglia {t:.2f}: fuori maschera {missed}, maschera ferma {extra}")


def _threshold(text):
    """Tipo argparse: soglia strettamente fra 0 e 1."""
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("la soglia deve essere fra 0 e 1, estremi esclusi")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Confronta le maschere del dataset sintetico con i pixel che il difetto cambia davvero.")
    parser.add_argument("--dataset", type=Path,
                        default=Path(project_path("MAD-Sim_3dgs", "synthetic_finer", "02Unicorn")),
                        help="cartella del dataset sintetico (default: Unicorn sullo splat fine; "
                             "il prototipo è in MAD-Sim_3dgs/synthetic/02Unicorn)")
    parser.add_argument("--thresholds", type=_threshold, nargs="+", default=THRESHOLDS,
                        help="soglie sulla differenza di colore (default: 0.02 0.05 0.10)")
    parser.add_argument("--figure-threshold", type=_threshold, default=FIGURE_THRESHOLD,
                        help="soglia usata nelle figure (default: 0.05)")
    args = parser.parse_args()
    report_rows = check_masks(args.dataset, args.thresholds, args.figure_threshold)
    print_report(report_rows, args.thresholds)
    print(f"\nFigure in {args.dataset / 'qualitative' / 'mask_check'}")
