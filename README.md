# PureSeg

PureSeg is an experimental remote-sensing vision project built on the
OpenMMLab MMEngine stack. The repository contains training and evaluation
configurations for semantic segmentation and instance segmentation, together
with dataset adapters and model components used by those configurations.

The current checkout is organised around two groups of task configurations.

| Task | Config directory | Main evaluation metrics |
| --- | --- | --- |
| Semantic segmentation | [`configs/sem`](configs/sem) | `IoUMetric` with mIoU, mDice, and mFscore |
| Instance segmentation | [`configs/ins`](configs/ins) | `CocoMetric` with bbox and mask metrics |

The repository includes local copies of the `mmseg`, `mmdet`, and
`mmpretrain` packages used by the configurations. The `rsseg` package contains
the project-specific datasets, models, evaluation code, and registry setup.

## Installation

The project uses Python, PyTorch, MMCV 2.x, and MMEngine. Install a PyTorch
build that matches the machine before installing the project dependencies.
The repository does not pin a CUDA or PyTorch build because that choice depends
on the host system.

```bash
git clone https://github.com/tensornull/PureSeg.git
cd PureSeg

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install the PyTorch build for the host from https://pytorch.org/get-started/locally/
python -m pip install -r requirements.txt

# Install the MMCV wheel that matches the installed PyTorch build.
mim install mmcv

python -m pip install -e .
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

`rsseg` checks that the installed MMEngine version is at least `0.3.0` and
less than `1.0.0`. The requirements file intentionally leaves PyTorch and
MMCV to the installation step above because their wheels are platform and
CUDA dependent.

## Datasets and expected layouts

Datasets are not committed to the repository. The top-level `data/` directory
is ignored by Git except for its README, so place the data there or update the
paths in the selected configuration.

The custom task configurations currently point to these datasets.

| Task | Dataset class | Classes in the task configs | Default path in the configs |
| --- | --- | --- | --- |
| Semantic segmentation | `PotsdamDataset` | ISPRS Potsdam land-cover classes | `data/potsdam` |
| Semantic segmentation | `AeroRITDataSet` | Buildings, Vegetation, Roads, Water, Cars, and Unspecified | `data/AeroRIT/aerorit` |
| Instance segmentation | `NWPUInsSegDataset` | 10 NWPU VHR-10 object categories | A machine-specific NWPU path in most configs |
| Instance segmentation | `iSAIDDataset` | 15 foreground iSAID categories | `data/iSAID_patches` |
| Instance segmentation | `WhuBuildingDataset` | Building | A machine-specific WHU path in the Mask2Former WHU configs |

The repository also includes a COCO Mask R-CNN configuration as a general
baseline. It is not one of the remote-sensing dataset adapters listed above.

### Semantic segmentation layouts

Potsdam and AeroRIT semantic configurations use the same split structure.

```text
data/<dataset>/
├── img_dir/
│   ├── train/
│   └── val/
└── ann_dir/
    ├── train/
    └── val/
```

Potsdam images and labels are PNG files after conversion. AeroRIT images are
TIFF files and the labels are PNG files. The AeroRIT configurations use
`LoadSingleRSImageFromFile` and set `num_bands = 51`, so the input band count
and normalization values must match the files being used. Some Potsdam
experiment files also retain `num_bands = 51` in the ResNet input. Check
`model.backbone.in_channels` against the actual imagery before using those
files.

The Potsdam conversion utility creates the layout above from the downloaded
Potsdam archives.

```bash
python tools/data_convert/potsdam.py \
  --dataset_path /path/to/potsdam/archives \
  --out_dir data/potsdam
```

### Instance segmentation layouts

iSAID configurations expect COCO-style annotations and image directories.

```text
data/iSAID_patches/
├── train/
│   ├── images/
│   └── instancesonly_filtered_train.json
└── val/
    ├── images/
    └── instancesonly_filtered_val.json
```

The NWPU configurations use an image directory named `positive image set` and
COCO-style `nwpu-instances_train.json` and `nwpu-instances_val.json` files.
The WHU configurations use `train/image`, `val/image`, and `ann/train.json`
or `ann/val.json` beneath the configured root.

Most NWPU and WHU files retain absolute paths from the original experiments.
Before running one of those files, update `data_root`, the train and validation
`ann_file` values, and `val_evaluator.ann_file` together. A few experiment
files also contain historical checkpoint or resume settings. Set
`load_from = None` and `resume = False` when starting a fresh run. Check the
actual `dataset_type` field because some filenames are historical labels.

## Configuration files

Configuration files are standalone experiment snapshots. Values near the top
of each file control the batch size, number of workers, learning rate, number
of epochs, and validation interval. The `model` dictionary selects the model,
backbone, decode head, loss functions, and test mode. The dataloader blocks
select the dataset class, data root, split paths, and preprocessing pipeline.

The `_base_` directories under `configs/sem` and `configs/ins` contain reusable
OpenMMLab dataset, model, runtime, and schedule fragments. The files listed
below are the top-level experiment configurations.

When adapting a configuration, update the dataset and model together.

1. Set `dataset_type` and `data_root`, then update every train, validation, and
   test dataloader that uses those variables.
2. Update the annotation files and `val_evaluator.ann_file` for COCO-style
   instance datasets.
3. Keep `num_classes` aligned with the dataset metadata. Instance configs use
   `num_things_classes` and `num_stuff_classes`.
4. Match `model.backbone.in_channels` and the preprocessor mean and standard
   deviation to the number and ordering of image bands.
5. Adjust `batch_size`, `num_workers`, `start_lr`, `max_epochs`, and
   `val_interval` for the available resources and experiment budget.

For small runtime changes, use `--cfg-options` instead of editing the file.
For path changes, editing the config is clearer because several annotation
paths are written as literal strings in the historical instance configs.

### Semantic segmentation configurations

The active semantic configurations are grouped below by dataset and model.

**Potsdam with DeepLabV3+**

- `configs/sem/deeplabv3+_dinov2-large_potsdam.py`
- `configs/sem/deeplabv3+_eva02-small_potsdam.py`
- `configs/sem/deeplabv3+r50_potsdam_test.py`

**Potsdam with Mask2Former**

- `configs/sem/mask2former_dinov2-large_potsdam.py`
- `configs/sem/mask2former_dinov2-large_potsdam2.py`
- `configs/sem/mask2former_dinov2-small_potsdam.py`
- `configs/sem/mask2former_eva02-tiny_lr_mult_potsdam.py`
- `configs/sem/mask2former_eva02-tiny_potsdam.py`
- `configs/sem/mask2former_eva02-tiny_potsdam2.py`
- `configs/sem/mask2former_r50_potsdam.py`
- `configs/sem/mask2former_sam-base_potsdam.py`

**AeroRIT with DeepLabV3+ and Mask2Former**

- `configs/sem/deeplabv3+_res50_aeroit.py`
- `configs/sem/mask2former_dinov2-small_aerorit.py`
- `configs/sem/mask2former_eva02-tiny_aerorit.py`
- `configs/sem/mask2former_r50_aerorit.py`

`configs/sem/test.py` is an additional experiment configuration. It is useful
for inspecting a configuration, but it is not a separate dataset adapter.

### Instance segmentation configurations

**NWPU VHR-10 with Mask R-CNN**

- `configs/ins/mask-rcnn_dinov2_fpn_1x-wandb_nwpu.py`
- `configs/ins/mask-rcnn_r50_fpn_1x-wandb_nwpu.py`
- `configs/ins/mask-rcnn_sam-h_fpn_1x-wandb_nwpu.py`
- `configs/ins/mask-rcnn_sam-h_fpn_1x-wandb_nwpu_pl-metric.py`
- `configs/ins/mask-rcnn_sam-h_sam-aggregator_1x-wandb_nwpu.py`
- `configs/ins/mask-rcnn_sw-t_fpn_1x-wandb_nwpu.py`

**NWPU VHR-10 with Mask2Former**

- `configs/ins/mask2former_convnextv2-large_nwpu.py`
- `configs/ins/mask2former_convnextv2-tiny_nwpu.py`
- `configs/ins/mask2former_dinov2-base_nwpu.py`
- `configs/ins/mask2former_dinov2-large_nwpu.py`
- `configs/ins/mask2former_dinov2-small_nwpu.py`
- `configs/ins/mask2former_eva02_tiny_nwpu.py`
- `configs/ins/mask2former_r50_nwpu.py`
- `configs/ins/mask2former_sam-b_nwpu.py`
- `configs/ins/mask2former_sw-t_nwpu.py`
- `configs/ins/mask2former_swin-t_nwpu.py`
- `configs/ins/mask2former_swv2-t_nwpu.py`

**WHU Building with Mask2Former**

- `configs/ins/mask2former_dinov2-base_whu.py`
- `configs/ins/mask2former_dinov2-small_whu.py`
- `configs/ins/mask2former_eva02_tiny_whu.py`

**iSAID**

- `configs/ins/mask-rcnn_r50_fpn_1x-wandb_isaid.py`
- `configs/ins/mask2former_eva02_isaid.py`
- `configs/ins/mask2former_r50_isaid.py`
- `configs/ins/mask2former_swv2-t_isaid.py`

**Historical or inconsistent experiment labels**

- `configs/ins/mask2former_ InternImage-tiny_nwpu.py` has an NWPU dataset
  class but a WHU data root and a `mmpretrain.VisionTransformer` backbone with
  `arch='base'`.
- `configs/ins/mask-rcnn_r50_fpn_1x-wandb_whu.py` is named for WHU but currently
  uses `NWPUInsSegDataset` and NWPU paths.

**Other baselines and experiments**

- `configs/ins/mask-rcnn_r50_fpn.py` is a generic Mask R-CNN baseline.
- `configs/ins/mask-rcnn_r50_fpn_1x-wandb_coco.py` targets COCO.
- `configs/ins/test.py` and `configs/ins/test2.py` are short experimental
  configurations. `test2.py` uses the project-specific `FoundFormer` model
  name.

## Model families

The configurations cover these model and backbone families.

| Task | Model families | Backbones used by the checked-in configs |
| --- | --- | --- |
| Semantic segmentation | DeepLabV3+ and Mask2Former | ResNet-50, ResNetV1c-50, DINOv2 Vision Transformer small or large, EVA02 Vision Transformer tiny, and ViT-SAM base |
| Instance segmentation | Mask R-CNN and Mask2Former | ResNet-50, DINOv2 Vision Transformer small, base, large, or giant, ViT-SAM base or huge, Swin Transformer tiny, Swin Transformer V2 tiny, ConvNeXt tiny or large, and the historical Vision Transformer experiment described above |

The `mask-rcnn_sam-h_sam-aggregator_1x-wandb_nwpu.py` configuration also uses
the project-specific `SAMAggregatorNeck`. The `rsseg/models` package contains
the custom model pieces and the `rsseg/datasets` package contains the project
dataset registrations.

## Training and evaluation

Set `PYTHONPATH` as shown in the installation section, make sure the selected
dataset paths are valid, and choose a configuration. A semantic segmentation
run can be started with the following commands.

```bash
python tools/train.py \
  configs/sem/mask2former_eva02-tiny_potsdam.py \
  --work-dir work_dirs/mask2former_eva02-tiny_potsdam
```

The single-GPU entry point accepts `--amp`, `--auto-scale-lr`, `--resume`, and
`--cfg-options`. For example, a smaller batch size can be supplied without
editing the file.

```bash
python tools/train.py \
  configs/sem/mask2former_eva02-tiny_potsdam.py \
  --work-dir work_dirs/mask2former_eva02-tiny_potsdam \
  --cfg-options train_dataloader.batch_size=2 val_dataloader.batch_size=2
```

After a checkpoint has been written, replace `checkpoint.pth` below with its
filename. Then evaluate it with `tools/test.py`.

```bash
python tools/test.py \
  configs/sem/mask2former_eva02-tiny_potsdam.py \
  work_dirs/mask2former_eva02-tiny_potsdam/checkpoint.pth
```

The distributed wrappers use the same arguments and accept the number of
processes after the configuration or checkpoint.

```bash
./tools/dist_train.sh \
  configs/sem/mask2former_eva02-tiny_potsdam.py 2 \
  --work-dir work_dirs/mask2former_eva02-tiny_potsdam

./tools/dist_test.sh \
  configs/sem/mask2former_eva02-tiny_potsdam.py \
  work_dirs/mask2former_eva02-tiny_potsdam/checkpoint.pth 2
```

For an instance segmentation starting point, use the iSAID configuration with
its relative data root after preparing the layout above.

```bash
python tools/train.py \
  configs/ins/mask2former_eva02_isaid.py \
  --work-dir work_dirs/mask2former_eva02_isaid
```

Many configurations enable `WandbVisBackend` in addition to the local
visualizer. Log in to Weights & Biases if online logging is desired, or remove
that backend or set W&B to offline mode for a local run.

## Analysis and demos

The [`tools/analysis_tools`](tools/analysis_tools) directory contains log,
benchmark, FLOPs, result, and confusion-matrix utilities. The
[`tools/data_convert`](tools/data_convert) directory contains the Potsdam and
WHU conversion scripts. The [`demo`](demo) directory contains evaluation
notebooks and a legacy RetinaFace demo. The notebooks are useful references
for the historical evaluation workflow, while the task configuration and
`tools/train.py` or `tools/test.py` are the main entry points for the current
segmentation experiments.

## Repository layout

```text
configs/                Task and reusable OpenMMLab configurations
data/                   Local dataset location, ignored by Git
demo/                   Evaluation notebooks and legacy demo code
mmdet/                  Local detection and instance-segmentation modules
mmpretrain/             Local pretrained backbones and utilities
mmseg/                  Local semantic-segmentation modules
rsseg/                  Project-specific datasets, models, and evaluation
tools/                  Training, testing, conversion, and analysis scripts
requirements.txt        Python dependencies that are independent of PyTorch/CUDA
```

## Acknowledgements

PureSeg uses the OpenMMLab MMEngine, MMDetection, MMSegmentation, and
MMPreTrain code structure and configuration conventions.
