"""Prova completa della parte 3 su dati finti, in CPU, senza MAD-Sim né GPU.

Crea in una cartella temporanea un piccolo dataset sintetico nel formato di populate.py, le immagini di
training "reali" con transforms_train.json e una valutazione di SplatPose finta nel formato di
evaluation_export.py; poi controlla, in ordine:

1. che le feature del backbone coincidano con quelle di ModelHelper di SplatPose (se utils_pose_est.py è
   importabile, cioè con LoFTR e le sue dipendenze installate; altrimenti il controllo viene saltato);
2. che metrics.evaluate_maps dia gli stessi numeri del codice di train_and_render.py;
3. lettura dei difetti, divisione train/val (per seed e per nome) e dataset (forme, valori, riproducibilità);
4. addestramento e valutazione delle teste single e two, figure comprese;
5. la griglia "main" di run_experiments.py e la Tabella 2, su cartelle temporanee;
6. check_splatpose.py sulla valutazione finta.

Le metriche ottenute sui dati finti non significano nulla: si controlla solo che tutto giri e che i numeri
siano calcolati come in SplatPose. Esempio: python -m detector.selftest  (circa 2-4 minuti in CPU)
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch

from .backbone import WEIGHTS
from . import data as data_module

OBJ = "99Fake"
SIZE = 256
VIEWS = 6


def _object_image(view, rng, defect=None, rgba=False, blur=0.0):
    """Un "oggetto" grigio (disco con una tacca che ruota con la vista) su sfondo bianco, ed eventuale difetto."""
    image = Image.new("RGBA" if rgba else "RGB", (SIZE, SIZE), (255, 255, 255, 0) if rgba else (255, 255, 255))
    draw = ImageDraw.Draw(image)
    shade = 110 + 10 * (view % 3)
    draw.ellipse((48, 48, 208, 208), fill=(shade, shade, shade, 255) if rgba else (shade,) * 3)
    angle = 2 * np.pi * view / VIEWS
    cx, cy = 128 + 60 * np.cos(angle), 128 + 60 * np.sin(angle)
    draw.rectangle((cx - 12, cy - 12, cx + 12, cy + 12), fill=(60, 60, 60, 255) if rgba else (60, 60, 60))
    mask = Image.new("L", (SIZE, SIZE), 0)
    if defect is not None:
        mdraw = ImageDraw.Draw(mask)
        x, y = rng.integers(80, 176, size=2)
        if defect == "Stains":
            box = (x - 10, y - 8, x + 10, y + 8)
            draw.ellipse(box, fill=(156, 51, 43, 255) if rgba else (156, 51, 43))
            mdraw.ellipse(box, fill=255)
        elif defect == "Burrs":
            box = (205, y - 4, 225, y + 4)
            draw.rectangle(box, fill=(shade,) * 3 + ((255,) if rgba else ()))
            mdraw.rectangle(box, fill=255)
        else:  # Missing: un pezzo del bordo diventa sfondo
            box = (40, y - 14, 70, y + 14)
            draw.rectangle(box, fill=(255, 255, 255, 0) if rgba else (255, 255, 255))
            mdraw.rectangle((48, y - 14, 70, y + 14), fill=255)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    return image, mask


def make_fake_defects(folder, seed, rng, count=2):
    """Difetti finti con i nomi e le cartelle di populate.py: per ogni tipo, `count` difetti visti da 3 viste."""
    for category in data_module.CATEGORIES:
        for kind in ("test", "reference", "ground_truth"):
            (folder / kind / category).mkdir(parents=True, exist_ok=True)
        for number in range(count):
            for view in range(number, VIEWS, 2):
                # I "rendering" sono un po' sfocati rispetto alle immagini reali, come uno splat.
                image, mask = _object_image(view, rng, defect=category, blur=0.8)
                stem = f"{category.lower()}_s{seed}_{number:04d}_view_{view:03d}"
                image.save(folder / "test" / category / f"{stem}.png")
                mask.save(folder / "ground_truth" / category / f"{stem}_mask.png")
                _object_image(view, rng, blur=0.8)[0].save(folder / "reference" / category / f"{stem}.png")


def make_fake_data(root):
    """Crea dati 3DGS finti, dataset sintetico e valutazione di SplatPose in `root`. Restituisce i percorsi."""
    rng = np.random.default_rng(0)
    data_dir = root / "MAD-Sim_3dgs" / OBJ
    (data_dir / "train").mkdir(parents=True)
    frames = []
    for view in range(VIEWS):
        image, _ = _object_image(view, rng, rgba=True)
        image.save(data_dir / "train" / f"train_{view:03d}.png")
        frames.append({"file_path": f"./train/train_{view:03d}", "transform_matrix": np.eye(4).tolist()})
    (data_dir / "transforms_train.json").write_text(json.dumps({"camera_angle_x": 0.7, "frames": frames}))

    synthetic = root / "synthetic" / OBJ
    for seed in (0, 1, data_module.VAL_SEED):
        make_fake_defects(synthetic, seed, rng)

    evaluation = root / "eval" / OBJ / "evaluation_test"
    (evaluation / "images").mkdir(parents=True)
    rows, maps, masks, labels = [], [], [], []
    categories = ["good"] * 8 + ["Burrs"] * 4 + ["Missing"] * 4 + ["Stains"] * 4
    for index, category in enumerate(categories):
        view = int(rng.integers(VIEWS))
        image, mask = _object_image(view, rng, defect=None if category == "good" else category)
        reference, _ = _object_image(view, rng, blur=1.0)
        reference = reference.transform(reference.size, Image.AFFINE, (1, 0, 2, 0, 1, -1), fillcolor=(255, 255, 255))
        name = f"{index:04d}_{category}_{index:03d}"
        item = evaluation / "images" / name
        item.mkdir()
        image.resize((800, 800)).save(item / "input.png")
        reference.resize((800, 800)).save(item / "reference.png")
        mask224 = (np.asarray(mask.resize((224, 224), Image.NEAREST)) > 127)
        Image.fromarray(mask224.astype(np.uint8) * 255).save(item / "mask.png")
        score = rng.random((224, 224)).astype(np.float32) * 0.5 + mask224 * rng.random() * 0.8
        maps.append(score)
        masks.append(mask224.astype(np.uint8))
        labels.append(0 if category == "good" else 1 + ["Burrs", "Missing", "Stains"].index(category))
        rows.append({"index": index, "image_path": f"/fake/{category}/{index:03d}.png", "category": category,
                     "dataset_class_id": labels[-1], "artifacts_dir": f"images/{name}"})
    maps = np.stack(maps)
    maps = (maps - maps.min()) / (maps.max() - maps.min())  # normalizzazione globale, come SplatPose
    for index, row in enumerate(rows):
        np.save(evaluation / row["artifacts_dir"] / "anomaly_map.npy", maps[index].astype(np.float32))
    with open(evaluation / "scores.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = splatpose_reference_metrics(maps, np.stack(masks), labels)
    (evaluation / "summary.json").write_text(json.dumps({"status": "complete", "metrics": metrics}))
    return data_dir, synthetic, evaluation


def splatpose_reference_metrics(scores, gt_mask, all_labels):
    """Le righe delle metriche di train_and_render.py, copiate senza modifiche (tranne i nomi in uscita)."""
    from sklearn.metrics import roc_auc_score
    from aupro import calculate_au_pro_au_roc
    per_pixel_rocauc = roc_auc_score(gt_mask.flatten(), scores.flatten())
    au_pro, au_roc, pro_curve, roc_curve = calculate_au_pro_au_roc(gt_mask, scores)
    img_scores = scores.reshape(scores.shape[0], -1).max(axis=1)
    gt_list_isano = np.asarray(all_labels) != 0
    img_roc_auc = roc_auc_score(gt_list_isano, img_scores)
    return {"image_auroc": float(img_roc_auc), "pixel_auroc": float(per_pixel_rocauc), "aupro": float(au_pro),
            "image_auroc_from_masks": float(au_roc)}


def check_backbone_matches_splatpose(pretrained):
    """Confronta le feature con quelle di ModelHelper (train_and_render.py), se il modulo è importabile."""
    try:
        import yaml
        from easydict import EasyDict
        from utils_pose_est import ModelHelper, update_config
    except Exception as error:  # noqa: BLE001
        print(f"1. backbone: confronto con ModelHelper saltato ({type(error).__name__}: {error})")
        return
    if not pretrained:
        print("1. backbone: confronto con ModelHelper saltato (pesi ImageNet assenti)")
        return
    from project_paths import project_path
    from .backbone import FrozenEfficientNet
    with open(project_path("PAD_utils", "config_effnet.yaml")) as handle:
        config = update_config(EasyDict(yaml.load(handle, Loader=yaml.FullLoader)))
    original_load = torch.load
    # Il codice originale chiama torch.load senza weights_only: da PyTorch 2.6 serve dirlo esplicitamente.
    torch.load = lambda *args, **kwargs: original_load(*args, **{"weights_only": False, **kwargs})
    try:
        reference = ModelHelper(config.net).eval()
    finally:
        torch.load = original_load
    reference.device = torch.device("cpu")
    ours = FrozenEfficientNet()
    batch = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        expected = reference(batch)
        got = ours(batch)
    worst = max((a - b).abs().max().item() for a, b in zip(expected, got))
    assert len(expected) == len(got) == 4 and worst == 0.0, f"feature diverse da ModelHelper (max {worst})"
    print("1. backbone: feature identiche a quelle di ModelHelper di SplatPose")


def main():
    from .evaluate import evaluate_run, compare_figure
    from .metrics import evaluate_maps
    from .train import TrainConfig, train
    from . import evaluate as evaluate_module, run_experiments, check_splatpose

    pretrained = Path(WEIGHTS).is_file()
    if not pretrained:
        print(f"Pesi ImageNet assenti ({WEIGHTS}): il backbone usa pesi casuali, il resto della prova vale lo stesso.")
    check_backbone_matches_splatpose(pretrained)

    root = Path(tempfile.mkdtemp(prefix="detector_selftest_"))
    try:
        data_dir, synthetic, evaluation = make_fake_data(root)

        # 2. Metriche: stesso risultato del codice di train_and_render.py.
        rng = np.random.default_rng(1)
        scores = rng.random((10, 224, 224)).astype(np.float32)
        gt = np.zeros((10, 224, 224), np.uint8)
        gt[5:, 50:90, 60:100] = 1
        scores[5:, 50:90, 60:100] += 0.3
        scores = (scores - scores.min()) / (scores.max() - scores.min())
        labels = [0] * 5 + [1] * 5
        expected = splatpose_reference_metrics(scores, gt, labels)
        got = evaluate_maps(scores, gt, labels)
        for key in expected:
            assert abs(expected[key] - got[key]) < 1e-9, (key, expected[key], got[key])
        print("2. metriche: identiche al codice di train_and_render.py")

        # 3. Lettura dei difetti, divisione e dataset.
        data_module.DATA_ROOT = root / "MAD-Sim_3dgs"  # load_manifest vi cerca le immagini reali
        files_before = sorted(synthetic.rglob("*"))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rows = data_module.load_manifest(synthetic)
        assert output.getvalue() == "", output.getvalue()  # con il seed di validazione non serve l'avviso
        defects = [r for r in rows if r["category"] != "good"]
        healthy = [r for r in rows if r["category"] == "good"]
        assert len(defects) == 3 * 3 * 2 * 3 and len(healthy) == VIEWS, (len(defects), len(healthy))
        assert all((r["split"] == "val") == (r["seed"] == data_module.VAL_SEED) for r in defects)
        assert {r["split"] for r in healthy} == {"train", "val"}
        assert all(r["real_image"].endswith(f"train_{r['view']:03d}.png") for r in rows), "vista reale sbagliata"
        assert all(Path(r["clean_render"]).name == Path(r["image"]).name for r in rows)
        assert sorted(synthetic.rglob("*")) == files_before, "load_manifest ha scritto nella cartella dei difetti"

        # Senza il seed di validazione si divide per nome, con l'avviso. Un file senza maschera viene saltato.
        one_seed = root / "one_seed" / OBJ
        make_fake_defects(one_seed, 0, rng, count=5)
        incomplete = sorted((one_seed / "ground_truth" / "Stains").glob("*.png"))[0]
        incomplete.unlink()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            fallback = data_module.load_manifest(one_seed)
        assert "Missing può trovarsi" in output.getvalue() and "1 immagini ignorate" in output.getvalue()
        assert incomplete.stem[:-len("_mask")] not in {Path(r["image"]).stem for r in fallback if r["mask"]}
        for category in data_module.CATEGORIES:
            names = {split: {r["variant"] for r in fallback if r["category"] == category and r["split"] == split}
                     for split in ("train", "val")}
            assert len(names["val"]) == 1 and len(names["train"]) == 4 and not names["train"] & names["val"], names
        train_rows = [r for r in rows if r["split"] == "train"]
        for source in ("render", "composite"):
            dataset = data_module.SyntheticPairs(train_rows, image_source=source, neg_ratio=0.5)
            item = dataset[0]
            assert item["image"].shape == item["reference"].shape == (3, 224, 224)
            assert item["mask"].shape == (1, 224, 224) and set(item["mask"].unique().tolist()) <= {0.0, 1.0}
            assert item["mask"].sum() > 0 and not item["is_good"]
            negative = dataset[len(dataset) - 1]
            assert negative["is_good"] and negative["mask"].sum() == 0
        fixed = data_module.SyntheticPairs(train_rows, deterministic=True, seed=3)
        assert torch.equal(fixed[2]["reference"], fixed[2]["reference"]), "validazione non riproducibile"
        single = data_module.SyntheticPairs(train_rows, need_reference=False)
        assert "reference" not in single[0]
        limited = data_module.SyntheticPairs(train_rows, categories=["Burrs"], max_positives=2)
        assert len(limited.positives) == 2 and all(r["category"] == "Burrs" for r in limited.positives)
        print(f"3. dati sintetici: {len(rows)} righe, divisione per seed e per nome, composite e render ok")

        # 4. Addestramento e valutazione.
        runs = {}
        for mode in ("single", "two"):
            config = TrainConfig(objects=[OBJ], synthetic_root=str(synthetic.parent), mode=mode, epochs=2,
                                 steps_per_epoch=3, batch_size=4, num_workers=0, pretrained_backbone=pretrained)
            runs[mode] = train(config, root / "runs" / mode, device="cpu", verbose=False)
            assert (runs[mode] / "done.json").is_file() and (runs[mode] / "best.pt").is_file()
            result = evaluate_run(runs[mode], [OBJ], device="cpu", save_maps=True, eval_dirs={OBJ: evaluation},
                                  verbose=False)[0]
            assert 0 <= result["metrics"]["image_auroc"] <= 1 and set(result["per_category"]) == {"Burrs", "Missing", "Stains"}
            assert abs(result["splatpose"]["metrics"]["pixel_auroc"]
                       - json.loads((evaluation / "summary.json").read_text())["metrics"]["pixel_auroc"]) < 1e-9
            assert (runs[mode] / f"examples_{OBJ}_seed0.png").is_file()
        assert train(config, root / "runs" / "two", device="cpu", verbose=False) == runs["two"]  # già fatto: saltato
        figure = compare_figure([runs["single"], runs["two"]], OBJ, eval_dir=evaluation, out=root / "compare.png")
        assert Path(figure).is_file()
        print("4. addestramento e valutazione: single e two ok, metriche di SplatPose coerenti, figure scritte")

        # 5. Griglia main e Tabella 2, su cartelle temporanee.
        run_experiments.RUNS_ROOT = root / "grid"
        run_experiments.RESULTS_DIR = root / "results"
        run_experiments.PAPER[OBJ] = (90.0, 99.0)
        evaluate_module.find_evaluation_dir = lambda obj, seed=0: evaluation
        base = dict(epochs=1, steps_per_epoch=3, batch_size=4, num_workers=0, synthetic_root=str(synthetic.parent),
                    pretrained_backbone=pretrained)
        run_experiments.run("main", [OBJ], [0], ["single", "two"], base, device="cpu")
        rows = run_experiments.collect("main")
        assert len(rows) == 2 and {r["mode"] for r in rows} == {"single", "two"}
        table = run_experiments.table2(rows, objects=[OBJ])
        assert OBJ in table
        print("5. griglia main e Tabella 2 ok:\n" + table)

        # 6. check_splatpose.
        _, ok = check_splatpose.check(OBJ, eval_dir=evaluation)
        assert ok
        print("6. check_splatpose: metriche ricalcolate uguali a summary.json")
        print("\nTutte le prove sono passate.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
