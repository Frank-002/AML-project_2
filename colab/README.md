# Running the team repository on Google Colab

How to run [Frank-002/AML-project_2](https://github.com/Frank-002/AML-project_2) (SplatPose + team scripts) on Google Colab, from scratch.

- **Notebook:** [`splatpose_colab.ipynb`](splatpose_colab.ipynb). Upload it to Colab with **File → Upload notebook**.
- **Tested:** Colab Pro, Python 3.13. Full run (setup, training, scoring) on an L4 on 2026-12-16; an earlier version on a T4 on 2026-11-23 with PyTorch 2.14.1+cu130.

The team code was written for Windows 11, Python 3.10, PyTorch 2.0.1 and CUDA 11.8. Colab has much newer software, so **five small fixes** are needed (see [Colab fixes](#5-colab-fixes)). The notebook applies them automatically.

---

## 1. Before starting

1. **Runtime → Change runtime type → L4 GPU** (recommended; T4 and A100 also work). Then click **Save**, then **Connect**.
2. Make sure you have about **4 GB free in Google Drive**. Everything is stored in `MyDrive/AML-project_2`, so it survives disconnects.
3. Run the cells **one at a time, top to bottom**, with the run button or Shift + Enter. Every cell skips work that's already done, so running a cell twice is safe.

## 2. The cells

| Cell | What it does | First time | Each new session |
|---|---|---|---|
| 1 | Mount Google Drive | yes | yes |
| 2 | Clone the team repo into Drive, or update it with `git pull` | clone | yes |
| 3 | Download the model checkpoints (LoFTR, EfficientNet-B4), about 200 MB | yes | skipped |
| 4 | Apply the Colab fixes, then build the two CUDA extensions (~5 min) | yes | yes |
| 5 | Install the Python libraries | yes | yes |
| 6 | Session setting (`torch.load`) + check: GPU, extensions, LoFTR import | yes | yes |
| 7 | Download and unzip MAD-Sim (~1 GB) | yes | skipped |
| 8 | Convert MAD-Sim to the 3DGS format → `MAD-Sim_3dgs/` (~10–20 min) | yes | skipped |
| 9 | Run SplatPose (`run_baseline.py`). Set `CLASSES` and `SEEDS` at the top | yes | continues |
| 10 | Show the end of the newest log (when Cell 9 fails) | if needed | if needed |
| 11 | Show the results table | at the end | at the end |
| 11b | Make the finer 3D model of Unicorn (only small Gaussians) | after Cell 9 | skipped |
| 12–17 | Optional: make one stain, missing part or burr by hand and look at it in 3D | repeat freely | repeat freely |
| 18 | Generator: random stains, burrs and missing parts, saved on Drive | after Cell 11b | if needed |
| 19 | Show the saved pictures of one toy (`TOY`): healthy, defect, mask | after Cell 18 or 21 | after Cell 18 or 21 |
| 20 | Show the same defects in 3D, each with its own sliders | after Cell 18 or 21 | after Cell 18 or 21 |
| 21a | Delete the generated dataset, to start again from empty (the trained splats are kept) | only on purpose | only on purpose |
| 21 | Dataset for Unicorn, Mallard, Owl and Cat: trains the missing toys, makes their finer splat, runs the generator (`N = 9` → up to 540 pictures) | yes | continues |
| 22–23 | Optional checks of the missing parts: how many cuts can be closed, and pictures of the cuts | if needed | if needed |

Cell 18 runs `python -m splat_editing.populate -c 02Unicorn -n 5 --seed 1` and saves to `MAD-Sim_3dgs/synthetic_random/02Unicorn/`: `test/` (defects), `reference/` (same views, healthy) and `ground_truth/` (masks). The same seed always chooses the same defects.

**After a disconnect or a change of GPU type:** run Cells 1–6, then Cell 9 again. Colab gives you a new machine, so the Drive mount, installed packages and environment variables are lost; the files on Drive are kept.

## 3. What gets installed

| What | How | Why |
|---|---|---|
| `diff-gaussian-rasterization` | `pip install --no-build-isolation ./submodules/diff-gaussian-rasterization` | CUDA rasterizer for Gaussian Splatting. Compiled for the installed PyTorch, so it's rebuilt every session. |
| `simple-knn` | `pip install --no-build-isolation ./submodules/simple-knn` | Nearest-neighbour distances used to initialize the Gaussians. **Install it in a separate command:** if two packages are in one `pip install` and one fails, pip installs neither. |
| `plyfile kornia loguru einops easydict yacs gdown wandb opencv-python` | `pip install -q ...` | Libraries imported by the code. **`loguru` is not in `requirements_2.txt`** but is imported by `PAD_utils/utils/supervision.py`. |
| PyTorch, torchvision, numpy, sklearn, scipy, Pillow | already in Colab | Newer than the versions in `requirements_2.txt`; don't reinstall them. |

`--no-build-isolation` means: build with the PyTorch that's already installed, instead of downloading a separate one just for the build.

**Don't** `pip install -r requirements_2.txt` on Colab. It pins `torch==2.0.1+cu118` and other old versions that don't exist for Python 3.13. We also tried `kornia==0.6.12`, which didn't install.

## 4. Data and checkpoints

| What | Where it goes | Source |
|---|---|---|
| Checkpoints `efficientnet-b4-6ed6700e.pth`, `indoor_ds_new.ckpt`, `net_best.pth` | `PAD_utils/model/`, plus a copy of the EfficientNet file in `retrieval/model/` | Google Drive file `16FOwaqQE0NGY-1EpfoNlU0cGlHjATV0V`, linked in `README_SplatPose.md` |
| MAD-Sim (20 toys) | `MAD-Sim/` in the repo root | Google Drive file `1XlW5v_PCXMH49RSKICkskKjd2A5YDMQq`, from the [PAD repository](https://github.com/EricLee0224/PAD) |
| Converted dataset | `MAD-Sim_3dgs/` | Created by `python prepare_lego_ad.py` (Cell 8) |

No paths need to be changed: `project_paths.py` finds everything relative to the repo folder.

Cell 8 checks for the **last** toy (`MAD-Sim_3dgs/20Puppy/transforms_test.json`), not just the folder. If a previous conversion stopped halfway, the half-made folder is deleted and the conversion runs again.

## 5. Colab fixes

The notebook makes these fixes **only in the Colab copy on Drive**. Don't commit them from Colab. Cell 2 undoes fixes 2, 3 and 5 before each `git pull`, so updating never conflicts, and applies them again right after. Cell 4 applies fix 1 and builds the CUDA extensions.

### Colab fix 1: `#include <cstdint>` in the rasterizer

Without it, the build of `diff_gaussian_rasterization` fails ("Failed to build installable wheels"): the newer C++ compiler on Colab no longer includes `<cstdint>` automatically, and the file uses types like `uint32_t`. Cell 4 adds the line at the top of `submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h`, once:
```
grep -q 'include <cstdint>' .../rasterizer_impl.h || sed -i '1i #include <cstdint>' .../rasterizer_impl.h
```

### Colab fix 2: kornia import

New kornia versions moved the `grid` module, so line 6 of `PAD_utils/utils/fine_matching.py`, `from kornia.utils.grid import create_meshgrid`, fails with `ModuleNotFoundError: No module named 'kornia.utils.grid'`. Cell 2 changes it to `from kornia.utils import create_meshgrid`, which works in old and new versions. `PAD_utils/utils/supervision.py` already imports it this way.

### Colab fix 3: defect masks back to 0/1

The masks are loaded as 0/1 floats and resized with `transforms.ToPILImage()`. New torchvision converts float images to 8-bit by multiplying by 255, so sklearn receives {0, 255} and the run fails at the evaluation with `ValueError: y_true takes value in {0, 255} and pos_label is not specified` in `precision_recall_curve`. Old torchvision kept 0/1. Cell 2 adds one line to `train_and_render.py`, after line 252 (`gt_mask = np.concatenate(...)`):
```python
gt_mask = (gt_mask > 0).astype(np.uint8)  # Colab fix: masks back to 0/1
```

### Colab fix 4: `torch.load` setting (no file changed)

Since PyTorch 2.6, `torch.load` loads only plain weights by default (`weights_only=True`), as a security measure. The code loads checkpoints with `torch.load(...)` in `utils_pose_est.py`, `coarse_pose.py`, `models/backbones/efficientnet/utils.py` and `gaussian_splatting/train.py`. Cell 6 restores the PyTorch 2.0 behaviour with an environment variable; the checkpoints come from the official LoFTR/OmniposeAD and EfficientNet sources:
```python
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
```
We set this before every run, so we haven't tested whether the run fails without it.

### Colab fix 5: training images as unsigned bytes

Newer Pillow versions reject signed bytes for RGB images, so training stops while loading the images with `TypeError: Cannot handle this data type: (1, 1, 3), |i1`. Runs whose splat is already trained skip this step, so they don't show the error. Cell 2 changes line 210 of `gaussian_splatting/scene/dataset_readers.py` from `np.array(arr*255.0, dtype=np.byte)` to `np.array(arr*255.0, dtype=np.uint8)`. On the 210 Unicorn training images, both give identical pixels.

### Making them permanent

Fixes 2, 3 and 5 also work with the old versions, so they could be committed to the team repo. Adding `loguru` to `requirements_2.txt` would complete the list. Fix 1 is in a submodule (the official 3DGS rasterizer), so it's better kept as a Colab step.

## 6. Running experiments (Cell 9)

```python
CLASSES = "02Unicorn"          # e.g. "02Unicorn 03Mallard 07Owl 16Cat"
SEEDS = "0 1"                  # e.g. "0 1 2 3 4"; finished seeds are skipped
!python run_baseline.py -c {CLASSES} -seeds {SEEDS} -out results/colab_baseline_results.csv
```

- `-out results/colab_baseline_results.csv` keeps the team's `results/baseline_results.csv` from being overwritten.
- **Time on an L4:** 24 min 51 s for Unicorn seed 1, with the LoFTR matches already computed.
- **Time on a T4, first toy and seed:** about 1.5–2.5 h.
  - LoFTR matches for the rough pose are computed once per toy and reused.
  - The 3DGS training (30,000 iterations) runs once per toy and seed.
- **The cell is silent while it runs.** Everything goes to `logs/baseline/<class>_seed<seed>.log`. To follow it, open **Terminal** at the bottom left (Colab Pro) and run:
  ```
  tail -f /content/drive/MyDrive/AML-project_2/logs/baseline/02Unicorn_seed0.log
  ```
  Press Ctrl + C to stop following; the run continues.
- **Restart-safe:** a finished run (one with a `summary.json`) is skipped. If the splat is already trained, only the evaluation is redone (`-train 0`).
- **"Run fallito" (= run failed)** is only the wrapper's message. The real error is at the end of the log: run Cell 10.

## 7. Errors we hit, and the fix for each

| Error | Cause | Fix |
|---|---|---|
| Colab "Failed to assign a backend" / T4 not available | No free GPUs | Try again later, or pick another GPU type |
| `CUDA_HOME not set`, `nvidia-smi: command not found` | CPU runtime | Runtime → Change runtime type → GPU |
| `Failed to build diff_gaussian_rasterization` | Missing `<cstdint>` | Colab fix 1 |
| `No module named 'simple_knn'` after a combined install | pip installs nothing if one package fails | Install `simple-knn` in a separate command |
| `No module named 'kornia.utils.grid'` | New kornia | Colab fix 2 |
| `No module named 'loguru'` | Not in the requirements | `pip install loguru` (Cell 5) |
| Cell 8 does nothing; `MAD-Sim_3dgs/02Unicorn` is missing | A half-made `MAD-Sim_3dgs` folder fooled the folder check | The new Cell 8 checks the last toy; or `rm -rf MAD-Sim_3dgs` and run it again |
| `y_true takes value in {0, 255}` | New torchvision scales the masks | Colab fix 3 |
| `Cannot handle this data type: (1, 1, 3), \|i1` | New Pillow rejects signed bytes | Colab fix 5 |

## 8. Results

Unicorn:

| | Image AUROC | Pixel AUROC | AUPRO |
|---|---:|---:|---:|
| Colab seed 0 (T4), 2026-11-23 | 95.99 | 99.59 | 95.35 |
| Colab seed 1 (L4), 2026-12-16 | 99.05 | 99.59 | 95.43 |
| Team PC, seed 0 (RTX 4070 SUPER, PyTorch 2.0.1) | 98.60 | 99.59 | 95.34 |
| Team PC, mean of 5 seeds | 98.3 ± 0.4 | 99.6 | n/a |
| Paper (SplatPose, Table 1/2) | 97.9 | 99.6 | n/a |

- The pixel-level metrics match. The image-level AUROC on Colab was 2.6 points lower than the team PC for seed 0, but above the team mean for seed 1.
- The image score is the **maximum** of the anomaly map, so a few bright pixels in a good image can change it.
- Two runs on different GPUs are too few to say whether Colab differs from the team PC. More seeds would tell.
