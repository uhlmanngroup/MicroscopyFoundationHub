# Preparing the benchmark datasets

Download the upstream releases and stage them outside the Git checkout.
Set `data_root` in [configs/paths.yaml](../configs/paths.yaml) or export
`DINO_PEFT_DATA_ROOT`. The examples below run from the repository root.

```bash
DATA="$(python -c 'from dino_peft.config import load_paths; print(load_paths()["data_root"])')"
EM="$DATA/EM"
DEEPBACS="$DATA/deepbacs"
```

Keep the raw releases and the generated `mapping.csv` files with the staged
datasets. See [dataset licenses and citations](attribution.md#datasets).

## Electron microscopy

Extract Lucchi++ and Kasthuri++ under `$EM/Lucchi++` and `$EM/Kasthuri++`.
Preserve the four original directories `Train_In`, `Train_Out`, `Test_In`,
and `Test_Out`. The benchmark expects 165 train and 165 test pairs for
Lucchi++, and 85 train and 75 test pairs for Kasthuri++.
[Lucchi++ and Kasthuri++ downloads](https://casser.io/connectomics/)

### VNC single-dataset split

Use Drosophila VNC stack 1. Set `STACK1` to the extracted `stack1` directory
containing `raw/` and `mitochondria/`. The original single-dataset benchmark
trains on slice IDs 00–16 and tests on 17–19.
[Drosophila VNC release](https://github.com/unidesigner/groundtruth-drosophila-vnc)

```bash
STACK1=/absolute/path/to/groundtruth-drosophila-vnc/stack1
mkdir -p "$EM/Droso/"{Train_In,Train_Out,Test_In,Test_Out}
for slice in {0..19}; do
  printf -v id '%02d' "$slice"
  split=Train
  if (( slice >= 17 )); then split=Test; fi
  ln -s "$STACK1/raw/$id.tif" "$EM/Droso/${split}_In/"
  ln -s "$STACK1/mitochondria/$id.png" "$EM/Droso/${split}_Out/"
done
```

### Corrected Lucchi++ and VNC pair

The paired benchmark uses the single-dataset VNC split. The composer matches
Lucchi++ masks by numeric slice ID and produces 182 train and 168 test pairs.
Use a fresh output directory.

```bash
python scripts/data/compose_em_datasets.py \
  --lucchi-root "$EM/Lucchi++" --out-root "$EM/PAIRED_LUCCHI_VNC_17_3" \
  --droso-train-images "$EM/Droso/Train_In" --droso-train-masks "$EM/Droso/Train_Out" \
  --droso-test-images "$EM/Droso/Test_In" --droso-test-masks "$EM/Droso/Test_Out"
```

### Corrected three-dataset benchmark

The corrected triplet preserves the VNC assignments from the original joint
benchmark. The seeded shuffle places slices 08, 00, and 03 in the test split
in that order. Each split also contains all the corresponding Lucchi++ and
Kasthuri++ slices.

If the original `$EM/TRIPLET` already exists on ScienceCluster, rebuild
`$EM/TRIPLET_LUCCHI_FIXED` and validate it.

```bash
mkdir -p logs
sbatch slurm/em/prepare_triplet_lucchi_fixed.sbatch
```

Starting from the three upstream releases, create the corrected triplet
directly. The final validator checks the Lucchi++ symlink targets and writes
a complete source mapping. Expected counts are 267 train and 243 test pairs.

```bash
TRIPLET="$EM/TRIPLET_LUCCHI_FIXED"
python scripts/data/compose_em_datasets.py \
  --lucchi-root "$EM/Lucchi++" --droso-stack1-root "$STACK1" --out-root "$TRIPLET"
python scripts/utils/compose_triplet_kasthuri.py \
  --kasthuri-root "$EM/Kasthuri++" --triplet-root "$TRIPLET"
python scripts/data/validate_triplet_lucchi_fixed.py \
  --dataset-root "$TRIPLET" --lucchi-root "$EM/Lucchi++" --write-mapping
```

Use `TRIPLET_LUCCHI_FIXED` for the versioned corrected suites. The original
`TRIPLET` and the older Lucchi++/VNC composite used lexically paired Lucchi++
files, which mismatched most images and masks.

## DeepBacs

Stage each species in `$DEEPBACS/single/<species>/<split>/{images,masks}`.
Use the train and test partitions from the source archive and match image and
mask stems. The table shows paths within each extracted archive.

| Species | Source image and mask directories within each split | Preparation | Train / test |
|---|---|---|---|
| `coli` | `{train,test}/brightfield` and `{train,test}/masks_RoiMap` | 512 × 512 tiles, stride 512 | 76 / 60 |
| `aureus` | `fluorescence_dataset/train/full_images/{fluorescence,masks}` and `fluorescence_dataset/test/{fluorescence,masks}` | Copy or link full images and masks | 7 / 5 |
| `subtilis` | `SplineDist_dataset/{train,test}/{fluorescence,masks}` | 512 × 512 tiles, stride 512 | 32 / 40 |

Download the [E. coli archive](https://zenodo.org/records/5550935), the
[S. aureus archive](https://zenodo.org/records/5550933), and the
[B. subtilis FtsZ archive](https://zenodo.org/records/5550968).

For each tiled species and split, set `SPECIES`, `SPLIT`, `SOURCE_IMAGES`,
and `SOURCE_MASKS` to the corresponding values from the table. The tiler
uses a full grid. At training and evaluation time the benchmark center-crops
an aligned 448 × 448 region from each tile or full image.

```bash
DESTINATION="$DEEPBACS/single/$SPECIES/$SPLIT"
python scripts/utils/tile_paired_dirs.py \
  --src-images "$SOURCE_IMAGES" --src-masks "$SOURCE_MASKS" \
  --dst-images "$DESTINATION/images" --dst-masks "$DESTINATION/masks" \
  --pair-mode stem --patch-size 512 --stride 512
```

Compose the three pairs and the triplet once all single datasets are staged.

```bash
python scripts/data/compose_deepbacs_datasets.py \
  --single-root "$DEEPBACS/single" --paired-root "$DEEPBACS/paired" \
  --triplet-dir "$DEEPBACS/triplet"
```

## MoNuSAC

Set `MONUSAC_RAW` to the directory containing the two extracted source
folders. Keep the official train and test splits. Each cell type gets its
own binary mask, and ambiguous annotations are treated as background.
The 448-pixel preparation drops images with a shorter side below 200 pixels,
resizes images with a shorter side from 200 through 447 pixels, and center
crops larger images. The epithelial and lymphocyte benchmark datasets each
contain 171 train and 61 test patches after preparation.
[MoNuSAC challenge data](https://monusac-2020.grand-challenge.org/Data/)

```bash
python scripts/data/prepare_monusac_datasets.py \
  --train-src "$MONUSAC_RAW/MoNuSAC_images_and_annotations" \
  --test-src "$MONUSAC_RAW/MoNuSAC Testing Data and Annotations" \
  --out-root "$DATA/monusac"
python scripts/data/prepare_monusac_448.py \
  --in-root "$DATA/monusac" --out-root "$DATA/monusac_448"
```

## Natural-image reference

For the optional domain-shift analysis, download the seeded Open Images
validation sample and stage the three domains with their metadata.

```bash
python scripts/data/download_openimages_subset.py \
  --out-dir "$DATA/openimages_500" --split validation --count 500 --seed 42
python scripts/data/stage_domain_shift_sets.py \
  --em-root "$EM" --deepbacs-root "$DEEPBACS/single" \
  --openimages-root "$DATA/openimages_500/images" \
  --openimages-count 220 --openimages-seed 42 --out-root "$DATA/domain_shift"
```
