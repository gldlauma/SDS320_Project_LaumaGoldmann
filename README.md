# Bordeaux wildfire (July 2026) – burnt-area mapping with a U-Net

SDS320 course project. A U-Net (`geoai-py`) is trained to map the **burnt area** of the wildfire south-west of
Bordeaux (July 2026) from very-high-resolution **Vantor RGB images (0.35 m)**. The workflow follows the course lesson
[L07 Binary segmentation workflow](https://hendrikwulf.github.io/sds320-jb/book/lessons/l07/binary-segmentation-workflow/).
At the end, the model is applied to the whole satellite scene and compared with an independent **Sentinel-2 dNBR**
burn map.

## Results

| | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| Validation (random tiles of the training area) | 0.931 | 0.951 | 0.967 | 0.958 |
| **Test** (held-out 20 % strip of each AOI) | **0.826** | 0.870 | 0.885 | 0.907 |
| Whole scene vs Sentinel-2 dNBR > 0.27 (20 m) | 0.857 | 0.922 | 0.918 | 0.926 |
| Whole scene vs Sentinel-2 dNBR > 0.1 (20 m) | 0.645 | 0.783 | 0.840 | 0.798 |

All scores are computed the way geoai computes them (mean over the two classes, burnt and not burnt). Burnt area over the
14 030 ha compared: **4 531 ha** in the U-Net map vs **4 377 ha** in the Sentinel-2 map (dNBR > 0.27).

![U-Net map vs Sentinel-2 dNBR](results/l07/figures/H_scene_vs_s2.png)

## Notebooks

Run them from the `notebooks/` folder, in this order:

| Notebook | What it does | Main outputs |
|---|---|---|
| `vantor_data_preparation.ipynb` | Reads the Vantor Open Data catalog, picks the pre/post-fire image pair (11 Jul / 2 Aug 2026), defines 10 areas of interest (AOIs), clips both images to them and reprojects the clips to UTM 30N (EPSG:32630, 0.35 m). | `data/aois/{aoi}_{pre,post}_clip_utm.tif`, `data/aois.gpkg`, `results/figures/aoi_overview.png` |
| `sentinel_data_preparation.ipynb` | Loads Sentinel-2 L2A scenes (21 Jul / 12 Aug 2026) from Earth Search and computes the dNBR (bands B8A and B12, 20 m) over the whole Vantor scene. Burnt = dNBR > 0.27 (Key & Benson 2006). | `data/sentinel2/s2_dnbr_extent.tif` |
| `semanticsegmentation.ipynb` | **Main notebook.** The L07 workflow: 3.1 load and check the data, 3.2 train/test split, 3.3 tiles, 3.4 training, 3.5 evaluation, 3.6 inference on the test strips, 3.7 error maps, 3.8 vectorisation, 3.9 the whole scene compared with Sentinel-2. | `models/`, `results/l07/` |

**Labels:** the burnt areas of the 10 AOIs were drawn by hand in QGIS on the post-fire image
(`data/aois/masks_v1_burnt_only/{aoi}_labels_burnt.gpkg`, `class` = 1). The AOIs are fully labelled: everything that is
not inside a burnt polygon counts as not burnt. `data/aois/masks/` is an earlier label version that also contains road
polygons (`class` = 2); it is not used.

**Train/test split:** from every AOI, a 20 % strip along one edge is held out as test data. A 90 m gap separates it
from the training area, so no training tile overlaps the test strip.

**Model:** U-Net with a ResNet34 encoder pre-trained on ImageNet, 2 classes, 512 × 512 px tiles with 50 % overlap,
batch size 8, learning rate 0.0001, 50 epochs (lesson: 0.001 and 20 epochs; 0.001 was unstable on this data).

## Repository structure

```
├── environment.yml              conda environment
├── notebooks/                   the three notebooks (see above)
├── data/
│   ├── aois.gpkg                outlines of the 10 AOIs
│   └── aois/masks_v1_burnt_only/  hand-drawn burnt-area labels (one GeoPackage per AOI)
├── models/
│   └── unet_burnt_l07/          hyperparameters, training history and summary (no weights, see below)
└── results/
    ├── figures/                 AOI overview
    └── l07/
        ├── figures/             figures of semanticsegmentation.ipynb
        └── predictions/         predicted burnt polygons of the test strips
```

## What is not in this repository

Satellite images, everything derived from them, and the model weights are **not uploaded** (see `.gitignore`): they are
too large and can be recreated.

| Missing | How to get it |
|---|---|
| AOI clips (`data/aois/*.tif`) | Run `vantor_data_preparation.ipynb` (reads the images over the internet). |
| Sentinel-2 dNBR (`data/sentinel2/`) | Run `sentinel_data_preparation.ipynb` (internet, no account needed). |
| Tiles, predictions, scene pieces | Created by `semanticsegmentation.ipynb`. |
| Model weights (`*.pth`, ~100 MB each) | Set `RETRAIN = True` in the setup cell of `semanticsegmentation.ipynb` and run it. Training took about 15 minutes on an NVIDIA RTX 5090 (GPU strongly recommended). |
| Whole post-fire scene for step 3.9 | See below. |

**Whole post-fire scene (step 3.9).** Download the post-fire image (3.6 GB) and reproject it to the same pixel grid as
the AOIs with GDAL:

```bash
mkdir -p data/raw/vantor data/processed/scene
curl -o data/raw/vantor/B150002101AF5610.tif \
  https://vantor-opendata.s3.amazonaws.com/events/Bordeaux-France-Wildfire-July-2026/B150002101AF5610.tif
gdalwarp -t_srs EPSG:32630 -tr 0.35 0.35 -tap -r bilinear \
  -co COMPRESS=DEFLATE -co TILED=YES -co BIGTIFF=YES \
  data/raw/vantor/B150002101AF5610.tif data/processed/scene/post_scene_utm.tif
```

## Setup

The environment was set up on 14.09.2026 with the help of Elias.

```bash
conda env create -f environment.yml
conda activate sds320
python -m ipykernel install --user --name sds320    # Jupyter kernel "sds320"
```

PyTorch is installed from conda-forge, not with pip: on macOS, a pip-installed torch brings its own OpenMP library,
which clashes with the conda one and crashes the kernel. The notebooks were run with Python 3.12 and geoai-py 0.43.
The model was trained on an NVIDIA RTX 5090 (CUDA ≥ 12.8); the notebooks also run on a Mac (Apple M4 Pro) using
the trained model.

## Data sources and references

- **Vantor Open Data**, event `Bordeaux-France-Wildfire-July-2026`:
  <https://vantor-opendata.s3.amazonaws.com/events/catalog.json>
- **Sentinel-2 L2A** via Earth Search (Element 84), collection `sentinel-2-c1-l2a`: <https://earth-search.aws.element84.com/v1>
- **geoai-py** (Qiusheng Wu): <https://github.com/opengeos/geoai>
- **Course lesson L07**, Binary segmentation workflow:
  <https://hendrikwulf.github.io/sds320-jb/book/lessons/l07/binary-segmentation-workflow/>
- Key, C. H. & Benson, N. C. (2006): Landscape Assessment (LA): Sampling and analysis methods. In: FIREMON: Fire Effects
  Monitoring and Inventory System, USDA Forest Service, Gen. Tech. Rep. RMRS-GTR-164-CD.
