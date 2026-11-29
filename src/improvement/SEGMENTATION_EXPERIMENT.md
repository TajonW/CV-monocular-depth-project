# Direction C segmentation comparison

This extension compares the unchanged metric baseline, the previously frozen
local RGB guided filter, and two independently tuned label-guided methods.

Both new methods share one OneFormer Swin-Tiny panoptic prediction per RGB
image. The semantic arm groups neighbors by category. The instance arm keeps
thing instances separate and groups stuff by category. Unlabelled pixels use
the original depth. The depth model is the same as in the initial Direction C
experiment, and both arms read the saved raw float32 meter predictions.

An edge is a horizontal or vertical adjacent pair of valid pixels with unequal
labels. Mark both pixel endpoints. Updates are restricted to the intersection
of the 3 px Chebyshev contour band and the original predicted-depth candidate
band. Candidate samples come from the same label, have positive original
depth, and are at least 2 px from the contour. Take their local median only
when at least eight samples are present. The output mixes it with the original
depth using the frozen depth-band weight and the method's selected alpha.

## Evaluation design

1. Reuse the earlier two curated development scenes and 24 seeded random
   development scenes for the pilot.
2. Try radii 5 and 9 px and alpha values 0.25 and 0.50 on the published 600
   selection images. Each method selects independently by lowest GT-boundary
   AbsRel subject to an overall AbsRel regression of at most 0.001 against
   the unchanged baseline. If all candidates exceed the budget, choose the
   smallest overall regression for diagnosis and flag it as over budget.
3. Evaluate both selected configurations on the same 195 held-out development
   images. Also fix radius 5 px and alpha 0.50 in both arms and change only
   the category/instance label map. Freeze the selected configurations before
   computing any test masks or depth metrics for this extension.
4. Evaluate every arm on the same official 654 images and the same crop,
   clipping, validity mask, equal-image aggregation and GT boundary band as
   the original Direction C study. The supplemental same-class instance band
   is the intersection of the GT boundary band with a 3 px neighborhood of
   adjacent predicted pixels of the same class and different instance IDs.
   Report image and pixel support, and use the same pixels for every method.
   This subset is defined by predicted segmentation, not by instance GT.

## Results

The 26-image pilot completed on the RTX 4070 Laptop GPU. Each arm
independently selected **radius 5 px, alpha 0.25** on the 600 selection
images. Both passed the full-image AbsRel budget. On the 195-image
validation split, boundary AbsRel went from 0.167706 for the baseline
to 0.166390 for local RGB, 0.167043 for semantic refinement, and 0.167018
for instance refinement.

| Method | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | GT boundary AbsRel ↓ | Nonboundary AbsRel ↓ | Changed pixels | Added ms/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original UniDepthV2 | 0.114546 | 0.398888 | 89.2217% | 0.170171 | 0.110078 | 0.00% | — |
| Local RGB guidance | **0.114458** | **0.397038** | **89.2312%** | **0.168876** | 0.110086 | 13.76% | 15.64 |
| Semantic boundaries | 0.114515 | 0.398332 | 89.2197% | 0.169563 | 0.110085 | 5.10% | 122.41 |
| Instance masks | 0.114513 | 0.398320 | 89.2198% | 0.169538 | 0.110085 | 5.20% | 122.68 |

Against the original result, boundary AbsRel improved for 501 images with
local RGB, 367 with semantic boundaries and 370 with instance masks. The new
methods changed roughly 5% of the valid pixels. Their area-specific means
improved over the original, with small changes in the full-image metrics.
Local RGB gave the lowest boundary error among the four methods and ran
with lower added cost. OneFormer took 108.02 ms per test image including
preprocessing and postprocessing, with a peak CUDA allocation of 597.99 MiB.

The predicted same-class instance subset contains **251 images and 138,001
valid pixels** in the GT boundary band. Equal-image mean boundary AbsRel
within this subset was 0.172639 (original), 0.170331 (RGB), 0.171516
(semantic), and 0.171180 (instance). With the separately planned
5 px / 0.50 fixed-parameter ablation on the development validation split,
the corresponding subset errors were 0.159359 (semantic) and 0.160488
(instance), across 85 images. Instance identity can help some boundaries,
but its relative benefit varied with setting and split.

## Examples and verification

- **NYU 300** has a large same-class/different-region support area. OneFormer
  assigns the chair/table area the same predicted class in this crop, but
  predicts separate region IDs. Boundary AbsRel is 0.302046 with category
  labels and 0.299582 with region IDs. The subset uses predicted labels, so
  the example also shows why it is not a semantic GT benchmark.
- **NYU 435** shows a foreground contour that the segmenter follows. Semantic
  and instance refinement both reach a boundary AbsRel of 0.305786, versus
  0.327052 for the RGB result in this image.
- **NYU 125** shows a clear depth jump at a door frame. Parts of both sides
  receive the same wall label, removing the cue where it would be needed.
  Boundary AbsRel is 0.218107 for both segmentation methods and 0.193955
  for local RGB.
- **NYU 915** shows a recognizable rocking-chair mask which fills gaps in
  the chair back. The four blur outputs have closely similar appearance
  under the same focal pixel and blur parameters.

All 2,616 per-image test rows use common validity and boundary masks. The
original and RGB metrics match those recorded in the earlier report, and
the regenerated RGB maps match the previously saved test maps exactly.
The two sets of 654 refined maps were saved and their course metrics were
recomputed from disk. See the [tables](../../results/tables/direction_c_seg)
and [figures](../../results/figures/direction_c_seg).

## Reproduce

Prepare the original Direction C development cache and completed RGB run
listed in `configs/direction_c_seg.yaml`. Install the supplemental libraries
in the project-local target from the working Part 2 Python/CUDA environment:

```powershell
python -m pip install --no-deps --target tmp/oneformer_deps -r requirements-direction-c-seg.txt
python scripts/prepare_oneformer.py --use-xet
python -m src.improvement.cache_oneformer pilot
python -m src.improvement.run_direction_c_seg pilot
python -m src.improvement.cache_oneformer development
python -m src.improvement.run_direction_c_seg development
python -m src.improvement.cache_oneformer test
python -m src.improvement.run_direction_c_seg test
python -m src.improvement.render_direction_c_seg
```

For a repeat experiment, set a new output folder in a copy of the YAML,
pass that copy via `--config`, and use new publication folders via
`--tables` and `--figures`. The segmentation cache is shared when the model,
implementation and inference settings match. Batch size is one. Segmentation
inference time includes preprocessing, CUDA execution and postprocessing to
480×640 CPU label maps. End-to-end added cost includes CPU depth refinement.

Checkpoint: [shi-labs/oneformer_ade20k_swin_tiny](https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny).
Model: [Jain et al., OneFormer](https://arxiv.org/abs/2211.06220).

The completed run used model revision `05f2812b1eccf9909b3897777450f8d68148cafc`
and official weight SHA-256
`909b07dbf4129c2bbb8df4498e35dcd46f305e3ec45329d3ff6d4f0360de27f3`.
The initial standard transfer timed out. The final checkpoint was assembled
from HTTP byte ranges and verified against the same official hash before
inference. `prepare_oneformer.py` reuses a matching local weight file.

## RGB plus instance refinement

The hybrid starts from the frozen local RGB prediction. At a segment boundary
with at least one thing instance, require a valid region ID and a supported
same-side depth median on both sides. Each median uses the frozen 5 px
window and eight-sample minimum from the instance arm. Accept pairs whose
relative median-depth difference exceeds 5%. Extend accepted endpoints by
up to 3 px within their own region and taper their weights through 1, 0.75,
0.50 and 0.25. Restrict the final weight map to pixels where the original
predicted-depth band and instance median both permit refinement.

The hybrid computes `rgb + beta * weight * (instance - rgb)`. Use
`beta=0.5` for the 26-image pilot. Select among beta values 0.25, 0.50,
0.75 and 1.0 on the same 600 development images, minimizing GT-band AbsRel
subject to a full-image AbsRel increase of at most 0.001 against RGB.
If the budget excludes all candidates, retain the smallest overall
regression for diagnosis. Beta zero is the RGB control. Record the
195-image validation result, freeze the selection, then evaluate all
654 official test images. Use identical GT masks for all four arms. For
localized analysis, use the accepted band, or its intersection with the GT
boundary band, for every method.

Reuse the existing depth and panoptic caches. The program recomputes the CPU
reference stages for timing, and verifies that both test reference maps match
the previously saved predictions exactly. The deployment cost estimate adds
the original OneFormer timings to the measured CPU postprocessing.

```powershell
python -m src.improvement.run_direction_c_hybrid pilot
python -m src.improvement.run_direction_c_hybrid development
python -m src.improvement.run_direction_c_hybrid test
python -m src.improvement.render_direction_c_hybrid
```

For another run, change `output_dir` in a copy of
`configs/direction_c_hybrid.yaml` and pass that path with `--config`.
Use new publication destinations with `--tables` and `--figures`.

### Hybrid results

The 600-image selection split chose **beta 0.25**. Boundary AbsRel
decreased from 0.166390 to 0.166328 on the 195-image development
validation split. The following test comparison uses that frozen beta.

| Method | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | GT-boundary AbsRel ↓ | Accepted GT-boundary AbsRel ↓ | Added ms/image |
|---|---:|---:|---:|---:|---:|---:|
| Original UniDepthV2 | 0.114546 | 0.398888 | 89.2217% | 0.170171 | 0.166386 | — |
| Local RGB guidance | 0.114458 | 0.397038 | 89.2312% | 0.168876 | 0.164257 | 16.07 |
| Instance masks | 0.114513 | 0.398320 | 89.2198% | 0.169538 | 0.165166 | 122.80 |
| RGB plus instance | 0.114454 | 0.397033 | 89.2314% | 0.168823 | 0.164118 | 140.77 |

The hybrid's absolute improvement against RGB was 0.000053 on the
full GT boundary band, or 0.031% relative. The paired boundary errors
improved on 345 images, worsened on 305 and tied on 4. On the
accepted band intersected with the GT boundary band, the improvement
was 0.000139. This shared diagnostic subset had 650 images and 3,272,054
valid pixels. The hybrid modified 4.13% of valid pixels relative to
the RGB result on average. Pixels outside the accepted band retained
their RGB depth exactly on every image.

The hybrid CPU stages took 32.75 ms per image. Including the previously
measured 108.02 ms per image for OneFormer gives an estimated added cost
of 140.77 ms per image over UniDepthV2, compared with 16.07 ms for the
RGB arm. The very small change in depth accuracy favors the RGB arm
when latency is important. OneFormer peak allocated CUDA memory was
597.99 MiB in the original segmentation run.

Test image 995 shows the largest boundary improvement (−0.002195) and
test image 1109 shows the largest regression (+0.001448). The figures
show where the hybrid changes the RGB map and how small those changes
are. The course metrics were recomputed from all 654 saved hybrid maps.
See the [test table and verification](../../results/tables/direction_c_hybrid)
and [paired depth and weight illustrations](../../results/figures/direction_c_hybrid).
