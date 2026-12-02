# Archaeological boundary detection from UAV orthomosaics

Deep-learning pipeline that maps **stone field-wall boundaries** (the ancient field grid at
Engaruka and similar sites) in UAV orthomosaics, and turns them into GIS layers:
centre-line **walls** and enclosed **fields** (plots), plus a probability raster.

```
orthomosaic.tif ──► cache @ target GSD ──► pseudo-labels (ridge + line filters)
                                             │   (+ your digitised walls, if any)
                                             ▼
                           UNet++ / ConvNeXt  multi-task network  ◄─── self-training rounds
                           (wall mask + distance map, BCE+Dice+clDice)      (teacher → student)
                                             ▼
                    sliding-window inference, 8x TTA, cosine blending
                                             ▼
          boundary_prob.tif   boundaries.gpkg {walls (lines), fields (polygons)}   preview.jpg
```

## Why it is built this way

There are no hand-drawn labels for this site yet, so training is **weakly supervised**:

1. **Pseudo-labels** (`boundary/pseudolabel.py`). Walls are lines of dark, shadow-casting stones
   on lighter soil. A response map combines local darkness, multi-scale Sato ridge filtering and
   oriented line integration (16 directions, 2 m), which favours continuous walls over scattered
   stones. Components are kept only if long (>= 2.5 m) and thin (mean width <= 1.2 m), which removes
   termite mounds, rock piles and bushes; vegetation (excess-green index) and its shadow are explicit
   negatives. Uncertain pixels are labelled *ignore*, never forced.
2. **Network** (`boundary/model.py`). Any `segmentation_models_pytorch` decoder on any `timm`
   encoder; default UNet++ + ConvNeXt-Small (ImageNet). Two heads: wall mask and a distance-to-wall
   map. The loss is masked BCE + Dice + **soft clDice** (topology-aware, penalises broken lines) +
   distance regression.
3. **Self-training** (`pipeline.relabel`). The trained model (teacher) relabels the whole mosaic;
   only confident pixels become labels for the next round (student), which recovers walls the
   hand-made filter missed and drops its false positives.
4. **Validation** on a spatially held-out vertical strip (with a 10 m gap, so no crop leaks), with
   pixel scores and tolerance-based line completeness / correctness.
5. **Vectorisation** (`boundary/vectorize.py`). Hysteresis threshold, skeleton, spur pruning,
   junction-aware polyline tracing; fields are polygonised from enclosed regions.

### Adding human labels (strongly recommended)

The model is bounded by its labels. Digitising walls in QGIS for even a few 50 x 50 m patches
will improve it a lot and gives an **honest** accuracy number:

1. In QGIS, create a line layer (`walls_manual.gpkg`) in the mosaic CRS and trace wall centre-lines.
2. Create a polygon layer (`walls_aoi.gpkg`) outlining the patches you traced *completely*.
3. Set in the config:
   ```yaml
   manual_labels: data/walls_manual.gpkg
   manual_aoi: data/walls_aoi.gpkg
   ```
4. Re-run `prepare` and training. Inside the AOI, your lines are ground truth (everything else is
   background); outside, pseudo-labels are used. Human labels always override self-training.
   Put an AOI patch inside the validation strip to get a real accuracy figure.

## Running

```bash
pip install -r requirements.txt

# everything (prepare -> train round 0 -> relabel -> train round 1.. -> predict + vectorise)
python -m boundary run --config configs/cpu.yaml        # CPU: 12.5 cm GSD, ResNet18 U-Net
python -m boundary run --config configs/colab.yaml      # GPU: 6.3 cm GSD, UNet++ ConvNeXt-S

# individual stages
python -m boundary prepare --config configs/colab.yaml
python -m boundary train   --config configs/colab.yaml --round 0
python -m boundary relabel --config configs/colab.yaml --round 0
python -m boundary predict --config configs/colab.yaml --ckpt work_gpu/models/round2/best.pt

# a new site: resampled automatically to the model's training GSD
python -m boundary predict --config configs/colab.yaml --ckpt work_gpu/models/round2/best.pt \
       --raster data/new_site.tif --out work_gpu/pred_new_site

# any setting can be overridden
python -m boundary train --config configs/colab.yaml --set train.iters=30000 model.encoder=tu-convnext_base
```

### Checking on a run while it trains

Open a second terminal in the project folder (training keeps running in the first):

```bash
python -m boundary status    --config configs/cpu.yaml   # stage, iteration, ETA, validation table
python -m boundary quicklook --config configs/cpu.yaml   # test the newest checkpoint on 3 spots
```

`quicklook` writes `work_cpu/quicklook/<round>_step<N>_spot<k>.jpg`: mosaic | prediction |
pseudo-label. Run it after each validation (every `train.val_every` iterations) and compare steps:
red should tighten onto the walls and leave mounds, bushes and loose stones alone. It uses 2 CPU
threads and no TTA, so it barely slows training. The raw log is `work_cpu/log.txt`.

Unit test (synthetic wall grid -> 12 fields): `python -m pytest tests` or `python tests/test_vectorize.py`.

### Google Colab (GPU)

`notebooks/colab_train.ipynb`: upload this folder to `MyDrive/ArchaeologyUAV/`, open the notebook
in Colab, choose a GPU runtime, run all. Each stage copies its results back to Drive, and a
disconnected session resumes from the last finished stage.

## Outputs (`<work_dir>/predictions/`)

| file | content |
|---|---|
| `boundary_prob.tif` | wall probability 0-255, georeferenced |
| `boundary_mask.tif` | binary wall mask after hysteresis |
| `boundaries.gpkg` | layer `walls` (LineString, `length_m`, `mean_prob`), layer `fields` (Polygon, `area_m2`, `perimeter_m`) |
| `preview.jpg` | probability overlay on the mosaic |
| `summary.json` | counts, total wall length, validation scores |

Training artefacts: `<work_dir>/models/round<k>/{best.pt,last.pt,history.json,config.yaml}`,
pseudo-labels `<work_dir>/pseudo/pseudo_labels.tif` (inspect in QGIS: 1 wall, 0 background,
255 ignore), log `<work_dir>/log.txt`.

## Layout

```
boundary/      config, raster I/O, pseudo-labels, dataset/augmentation, model+losses,
               training, inference, metrics, vectorisation, pipeline, CLI (__main__)
configs/       default.yaml (all options, documented), cpu.yaml, colab.yaml
notebooks/     colab_train.ipynb
src/           earlier rooftop-detection code from another project (not used here)
```

## Limits to keep in mind

* Without human labels, validation scores measure agreement with pseudo-labels on unseen ground,
  not true accuracy. Add a labelled AOI to the validation strip for a real number.
* Fields are only closed where walls are continuous; gaps wider than `vector.close_gap_m` leave
  plots open (they are then not output as polygons, but their walls are still in `walls`).
* Mosaics must be in a projected (metric) CRS. RGB 8-bit is expected; 16-bit is stretched.
