"""Splat "fine": lo splat sano di SplatPose riaddestrato con gaussiane piccole, per generare i difetti.

Lo splat della baseline rappresenta le facce piatte dei pezzi con poche gaussiane grandi: su Unicorn il 76%
della superficie è coperto da gaussiane con scala massima oltre 0.03 unità (circa 9 px), grandi quanto una
macchia intera del test set. Su questa rappresentazione né ricolorare né aggiungere gaussiane produce difetti nitidi
della dimensione di quelli di MAD. Lo script:

1. divide le gaussiane con scala massima oltre un limite usando la stessa operazione della densificazione di
   3DGS (due copie campionate dalla gaussiana, scale divise per 1.6), finché nessuna supera il limite;
2. riprende l'addestramento standard di 3DGS sulle sole immagini di training sane, riportando le scale sotto
   il limite dopo ogni passo dell'ottimizzatore;
3. misura la qualità rispetto allo splat originale e salva lo splat e le misure in refine_info.json.

Non si usano immagini di test né difetti: il risultato descrive ancora l'oggetto sano, solo con gaussiane più
piccole. Lo splat fine serve esclusivamente a generare i difetti sintetici; SplatPose e la valutazione
continuano a usare lo splat originale.

Esempio: python -m splat_editing.refine_splat -c 02Unicorn
"""

import argparse
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from torch import nn

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.scene import GaussianModel
from gaussian_splatting.scene.dataset_readers import getNerfppNorm, readCamerasFromTransforms
from gaussian_splatting.utils.camera_utils import loadCam
from gaussian_splatting.utils.general_utils import build_rotation
from gaussian_splatting.utils.loss_utils import l1_loss, ssim
from pose_estimation import checkpoint_path, load_render_settings
from project_paths import project_path


DATA_ROOT = Path(project_path("MAD-Sim_3dgs"))
SOURCE_RESULTS = "results_baseline_windows_0"  # splat di SplatPose della baseline, seed 0
OUTPUT_RESULTS = "results_finer_0"
SOURCE_ITERATION = 30000

# Limite sulla scala: circa 1.5 px alla distanza delle camere di training, cioè la larghezza del bordo
# delle macchie del test set di MAD-Sim (1-2 px).
MAX_SCALE = 0.005
ITERATIONS = 5000
DENSIFY_UNTIL = 3000


def load_cameras(dataset, data_dir, split):
    """Camere con le immagini di un file transforms_<split>.json, caricate come nel training ufficiale."""
    infos = readCamerasFromTransforms(str(data_dir.resolve()), f"transforms_{split}.json", dataset.white_background)
    return infos, [loadCam(dataset, idx, info, 1.0) for idx, info in enumerate(infos)]


def load_splat(dataset, path):
    splat = GaussianModel(dataset.sh_degree)
    splat.load_ply(str(path))
    return splat


@torch.no_grad()
def split_large_gaussians(splat, max_scale):
    """Divide le gaussiane oltre max_scale finché nessuna lo supera; restituisce il numero di passate.

    Ogni divisione è quella di GaussianModel.densify_and_split con N=2: i due nuovi centri sono campionati
    dalla gaussiana originale (stesso orientamento) e le scale sono divise per 0.8 * N = 1.6. Si lavora
    sui tensori prima di creare l'ottimizzatore, quindi non serve aggiornarne lo stato.
    """
    rounds = 0
    while True:
        large = splat.get_scaling.max(dim=1).values > max_scale
        if not large.any():
            return rounds
        rounds += 1
        stds = splat.get_scaling[large].repeat(2, 1)
        samples = torch.normal(torch.zeros_like(stds), stds)
        rotations = build_rotation(splat._rotation[large]).repeat(2, 1, 1)
        new = {
            "_xyz": torch.bmm(rotations, samples[..., None])[..., 0] + splat.get_xyz[large].repeat(2, 1),
            "_scaling": splat.scaling_inverse_activation(splat.get_scaling[large].repeat(2, 1) / 1.6),
            "_rotation": splat._rotation[large].repeat(2, 1),
            "_features_dc": splat._features_dc[large].repeat(2, 1, 1),
            "_features_rest": splat._features_rest[large].repeat(2, 1, 1),
            "_opacity": splat._opacity[large].repeat(2, 1),
        }
        for name, extra in new.items():
            values = torch.cat((getattr(splat, name)[~large], extra)).contiguous()
            setattr(splat, name, nn.Parameter(values.requires_grad_(True)))


def psnr(image, target):
    """PSNR in dB su tutti i canali, con immagini in [0, 1]."""
    mse = ((image - target) ** 2).mean().item()
    return 10 * math.log10(1 / max(mse, 1e-12))


@torch.no_grad()
def render_all(splat, cameras, pipeline, background):
    return [render(camera, splat, pipeline, background)["render"].clamp(0, 1) for camera in cameras]


def mean_psnr(images, targets):
    return sum(psnr(image, target) for image, target in zip(images, targets)) / len(images)


def refine(splat, cameras, pipeline, background, extent, max_scale, iterations, densify_until, monitor):
    """Riprende l'addestramento di 3DGS mantenendo ogni gaussiana entro max_scale.

    Learning rate, loss e densificazione sono quelli di default di gaussian_splatting/arguments, con due
    differenze: il learning rate delle posizioni parte 10 volte più basso, perché lo splat è già addestrato
    e deve solo riadattarsi dopo la divisione; la densificazione si ferma a densify_until per lasciare le
    ultime iterazioni a stabilizzare. Non si azzera l'opacità come nel training da zero, che distruggerebbe
    lo splat già addestrato; per lo stesso motivo il limite sulla dimensione in pixel (20) vale da subito,
    come nella seconda metà del training ufficiale.
    """
    splat.spatial_lr_scale = extent
    splat.max_radii2D = torch.zeros(len(splat.get_xyz), device="cuda")
    splat.training_setup(SimpleNamespace(
        percent_dense=0.01, position_lr_init=0.000016, position_lr_final=0.0000016, position_lr_delay_mult=0.01,
        position_lr_max_steps=iterations, feature_lr=0.0025, opacity_lr=0.05, scaling_lr=0.005, rotation_lr=0.001,
    ))
    log_max_scale = math.log(max_scale)  # il PLY memorizza il logaritmo della scala
    order = []
    for iteration in range(1, iterations + 1):
        splat.update_learning_rate(iteration)
        if not order:  # come nel training ufficiale: ogni camera una volta per giro, in ordine casuale
            order = list(range(len(cameras)))
            random.shuffle(order)
        camera = cameras[order.pop()]
        package = render(camera, splat, pipeline, background)
        image, target = package["render"], camera.original_image.cuda()
        loss = 0.8 * l1_loss(image, target) + 0.2 * (1.0 - ssim(image, target))
        loss.backward()
        with torch.no_grad():
            if iteration < densify_until:
                visible = package["visibility_filter"]
                splat.max_radii2D[visible] = torch.max(splat.max_radii2D[visible], package["radii"][visible])
                splat.add_densification_stats(package["viewspace_points"], visible)
                if iteration > 500 and iteration % 100 == 0:
                    splat.densify_and_prune(0.0002, 0.005, extent, 20)
            splat.optimizer.step()
            splat.optimizer.zero_grad(set_to_none=True)
            # Il vincolo che rende lo splat "fine": nessuna gaussiana può tornare a crescere.
            splat._scaling.data.clamp_(max=log_max_scale)
        if iteration % 1000 == 0 or iteration == iterations:
            monitor(iteration)


def main():
    parser = argparse.ArgumentParser(description="Crea lo splat fine di un oggetto, da cui generare i difetti sintetici.")
    parser.add_argument("-c", "--object", default="02Unicorn", help="classe di MAD-Sim (default: 02Unicorn)")
    parser.add_argument("--max-scale", type=float, default=MAX_SCALE, help="scala massima delle gaussiane (default: 0.005)")
    parser.add_argument("--iterations", type=int, default=ITERATIONS, help="iterazioni di addestramento (default: 5000)")
    parser.add_argument("--densify-until", type=int, default=DENSIFY_UNTIL, help="ultima iterazione con densificazione (default: 3000)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="sostituisce uno splat fine già creato")
    args = parser.parse_args()

    model_dir = DATA_ROOT / SOURCE_RESULTS / args.object
    data_dir = DATA_ROOT / args.object
    output_dir = DATA_ROOT / OUTPUT_RESULTS / args.object
    output_ply = output_dir / "point_cloud.ply"
    if output_ply.exists() and not args.overwrite:
        raise FileExistsError(f"{output_ply} esiste già: usa --overwrite per ricrearlo.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset, pipeline, background = load_render_settings(str(model_dir))
    train_infos, train_cameras = load_cameras(dataset, data_dir, "train")
    _, test_cameras = load_cameras(dataset, data_dir, "test")
    extent = getNerfppNorm(train_infos)["radius"]
    # Una vista di training su cinque per misurare la qualità durante e dopo l'addestramento.
    eval_cameras = train_cameras[::5]
    eval_targets = [camera.original_image.cuda() for camera in eval_cameras]

    source_path = Path(checkpoint_path(model_dir, SOURCE_ITERATION))
    original = load_splat(dataset, source_path)
    original_eval = render_all(original, eval_cameras, pipeline, background)
    original_test = render_all(original, test_cameras, pipeline, background)
    metrics = {"original": {"gaussians": len(original.get_xyz), "psnr_train": mean_psnr(original_eval, eval_targets)}}
    print(f"splat originale: {metrics['original']['gaussians']:,} gaussiane, PSNR training {metrics['original']['psnr_train']:.2f} dB")
    del original

    splat = load_splat(dataset, source_path)
    start = time.time()
    rounds = split_large_gaussians(splat, args.max_scale)
    split_eval = render_all(splat, eval_cameras, pipeline, background)
    metrics["after_split"] = {"rounds": rounds, "gaussians": len(splat.get_xyz), "psnr_train": mean_psnr(split_eval, eval_targets)}
    print(f"dopo la divisione ({rounds} passate): {len(splat.get_xyz):,} gaussiane, "
          f"PSNR training {metrics['after_split']['psnr_train']:.2f} dB")

    def monitor(iteration):
        images = render_all(splat, eval_cameras, pipeline, background)
        print(f"iterazione {iteration}: {len(splat.get_xyz):,} gaussiane, PSNR training {mean_psnr(images, eval_targets):.2f} dB, "
              f"rispetto all'originale {mean_psnr(images, original_eval):.2f} dB, {time.time() - start:.0f} s", flush=True)

    refine(splat, train_cameras, pipeline, background, extent, args.max_scale, args.iterations, args.densify_until, monitor)

    finer_eval = render_all(splat, eval_cameras, pipeline, background)
    finer_test = render_all(splat, test_cameras, pipeline, background)
    metrics["finer"] = {
        "gaussians": len(splat.get_xyz),
        "max_scale": splat.get_scaling.max().item(),
        "psnr_train": mean_psnr(finer_eval, eval_targets),
        # Le immagini di test non corrispondono alle pose del loro file (PSNR circa 15 dB anche per lo splat
        # originale): per le viste nuove si confrontano solo i render dei due splat.
        "psnr_vs_original_train_views": mean_psnr(finer_eval, original_eval),
        "psnr_vs_original_test_views": mean_psnr(finer_test, original_test),
        "seconds": time.time() - start,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    splat.save_ply(str(output_ply))
    info = {
        # Percorso relativo alla cartella dei dati, così il file non contiene percorsi della macchina.
        "source": source_path.relative_to(DATA_ROOT).as_posix() if source_path.is_relative_to(DATA_ROOT) else str(source_path),
        "object": args.object, "max_scale": args.max_scale, "iterations": args.iterations,
        "densify_until": args.densify_until, "seed": args.seed, "metrics": metrics,
    }
    (output_dir / "refine_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    finer = metrics["finer"]
    print(f"splat fine: {finer['gaussians']:,} gaussiane (scala massima {finer['max_scale']:.4f}), "
          f"PSNR training {finer['psnr_train']:.2f} dB (originale {metrics['original']['psnr_train']:.2f}), "
          f"rispetto all'originale {finer['psnr_vs_original_train_views']:.2f} dB su viste di training e "
          f"{finer['psnr_vs_original_test_views']:.2f} dB su viste nuove, {finer['seconds']:.0f} s")
    print(f"salvato in {output_dir}")


if __name__ == "__main__":
    main()
