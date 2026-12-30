# Notes for the report: limits of the synthetic defects

These are notes on what we saw in the generated dataset, to use in the discussion part of the report.

## The dataset

- 4 toys: 02Unicorn, 03Mallard, 07Owl, 16Cat (these are the toys with parameters in `calibration/params.json`).
- Seed 0, 9 defects per type (Stains, Burrs, Missing) for each toy, each defect seen from 5 random training cameras.
- 539 test pictures in total (one Cat burr was visible in only 4 views). Each picture comes with a healthy picture from the same camera (`reference/`) and a defect mask (`ground_truth/`).
- The defects are made by editing the Gaussian splat of the healthy toy:
  - Stains: the colour of a group of Gaussians is changed.
  - Burrs: new Gaussians are added on the surface.
  - Missing: a piece is removed (opacity 0) and a flat lid is added on the cut.
- The mask is made by rendering only the edited Gaussians, white on black.

## Missing parts: what works and what does not

The splat only describes the outer surface of the toy. There is nothing inside, so when a piece is cut off, the inside of the cut must be invented. We close it with a flat lid placed on the cut plane.

Convincing cases:
- Small parts that come off whole, for example the centre of an eye on Cat. The piece comes off cleanly and the lid is a simple disk.

Unconvincing cases (seen on Cat):
- Cuts through big blocks with a complex shape, for example the top of the head. The edge of the cut has spikes, because the section of the block is irregular and a flat lid cannot follow it.
- Cuts next to another part, for example the grey plate next to the black body. Small "bites" appear in the body near the cut.
- Cuts that go through a stud instead of taking it off whole. A stud is hollow, so its section is a ring. The result is a ragged half stud with loose specks around it.

What we tried:
- Smoothing the outline of the lid. This closed the small gaps between the lid and the wall, but not the spikes.
- Checking the plane of the lid. It matches the real cut within 1 degree, so the plane is not the problem.
- Making the lid follow the outline of the part that stays. This did not remove the spikes and halved the number of usable places on Cat, so we did not keep it.

The generator also rejects cuts automatically when the section is not full enough or is split into several separate pieces. These checks remove some bad cuts, but not all of them.

## Repeated defects

Places are grouped into zones (places closer than 0.12 are in the same zone), and the defects go through the zones in turn. Missing parts have few zones (Unicorn 11, Mallard 10, Owl 12, Cat 8 in the final run), so with 9 defects per toy some cuts are in the same area and look similar.

## Defects that are hard to see

Some defects are hard or impossible to see with the human eye in a given picture:
- A view is saved when the defect covers at least 100 pixels of the mask, so in some views the defect is only a small patch.
- A missing part can be on the side of the toy facing away from the camera, or be a small piece whose loss hardly changes the shape. Example: on a Unicorn missing picture we could not tell what was missing without looking at the mask.
- A stain can have a colour close to the toy's colour.

The real MAD test set also has small and subtle defects. A model can still find them because it compares the picture with a rendered healthy view, not with what a person would notice. For the report, the healthy picture and the mask are needed to show where a defect is.

These cases make the image-level task harder and affect the scores. They are worth showing in the report next to clear cases.

## Reproducibility

- The places are chosen with a fixed seed, but the GPU gives small rounding differences, so the same seed does not always give the same places. Example on Cat: 22 places in 7 zones on one GPU, 23 places in 8 zones on Colab.
- For this reason the dataset is generated once and saved. All experiments use the saved pictures, not a new generation.

## Other limits

- Only 4 of the 20 MAD toys have defects.
- The size and colour settings in `calibration/params.json` come from statistics of the MAD defects. We should check with the team how to describe this in the report, since the project says the MAD test set is used only for evaluation.
- The pictures are renders of the splat. The healthy and defect pictures have the same splat quality, so the defect is the only difference between them. Real photos have other differences (lighting, noise) that our dataset does not have.

## Numbers to add

Mask size per type (mean and smallest number of pixels) would show how many defects are small. In Colab:

```python
import numpy as np, glob
from PIL import Image
for kind in ("Stains", "Burrs", "Missing"):
    areas = [(np.array(Image.open(p)) > 0).sum() for p in glob.glob(f"MAD-Sim_3dgs/synthetic_random/*/ground_truth/{kind}/*_mask.png")]
    print(kind, len(areas), "mean", int(np.mean(areas)), "min", min(areas), "under 500:", sum(a < 500 for a in areas))
```
