# Build the FLMS dataset

[English](README.md) · [中文](README_ZN.md)

Complete steps 1 and 2 of the [reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md) to download the archives and annotations, set `CODE` and `DATA`, and configure script paths. Run the commands below from the repository root.

## Build crops and pair manifests

1. Set the MAT path in `run01` to `$DATA/FLMS/release_data/500_image_dataset.mat` and its output to `$DATA/FLMS/metas/flms_crops.json`.

   ```bash
   d="$DATA/FLMS"; s="$CODE/FLMS/scripts"
   python "$s/run01_gen_flms_crops.py"
   python - "$d" <<'PY'
   import json
   import sys
   from pathlib import Path

   root = Path(sys.argv[1])
   annotations = json.loads((root / "metas/flms_crops.json").read_text())
   matched = {
       name: boxes for name, boxes in annotations.items()
       if (root / "images" / name).is_file() and (root / "results_x4" / name).is_file()
   }
   if not matched:
       raise ValueError("No released images match the FLMS annotation names")
   (root / "metas/flms_crops_release.json").write_text(json.dumps(matched, indent=2))
   PY
   ```

2. Point `run02`'s `input_json` at `flms_crops_release.json`. Its `flms_zoom_pairs.json` feeds `run03`. Use the same `crops_x4/` for `run03` and `run04`.

   ```bash
   python "$s/run02_create_flms_crop_pairs.py"
   python "$s/run03_crop_imgs.py"
   python "$s/run04_create_zoomin_pairs.py"
   ```

After building the pairs, return to [step 4 of the reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md#4-generate-and-merge-pair-instructions) to label and merge the editing instructions.

## Script reference

| Script | Inputs and outputs |
| --- | --- |
| [`run01_gen_flms_crops.py`](scripts/run01_gen_flms_crops.py) | Read `release_data/500_image_dataset.mat` with SciPy and export `flms_crops.json`. |
| [`run02_create_flms_crop_pairs.py`](scripts/run02_create_flms_crop_pairs.py) | Use original image dimensions to find larger boxes with the same aspect ratio. Filter by area ratio and write `flms_zoom_pairs.json`. |
| [`run03_crop_imgs.py`](scripts/run03_crop_imgs.py) | Read the box pairs and crop the smaller regions from the upscaled originals into `crops_x4/`. |
| [`run04_create_zoomin_pairs.py`](scripts/run04_create_zoomin_pairs.py) | Scan generated crops and group them by original image and aspect ratio. Write `train_zoomin_*.json`. |
| [`run05_label_zoomin_text.py`](scripts/run05_label_zoomin_text.py) | Optional labeler. Generate per-pair instruction JSON from the pair manifest. |

### How the scripts fit together

- The MATLAB annotations and upscaled images are external inputs. The first two steps require SciPy and Pillow. Matplotlib is used for filter previews.
- Step 5 defaults to `train_zoomin_pairs_686.json`. Point it at the actual output of step 4. This labeler uses an OpenAI-compatible service. The shared labeler described in the reproduction guide is also available.

### Auxiliary scripts

- Visualization: [`vis_crops.py`](scripts/vis_crops.py), [`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py), [`vis_zoom_pairs.py`](scripts/vis_zoom_pairs.py)
