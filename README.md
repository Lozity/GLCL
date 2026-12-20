# Global-Local Correlation Learning for Multi-Label Confidence Calibration

Guangsen Luo, Wenyong Zou, Haojie Li, Zhijing Yang, and Tianshui Chen

GLCL uses global and local correlations between labels to calibrate multi-label image classifiers. This repository provides the training and evaluation code for the full GLCL method with SSGRL, C-Tran and SGRE on MS-COCO 2014 and Visual Genome 200 (VG-200).

Start with glcl/utils/label_smoothing_glcl.py to see how the two modules produce soft labels. For training, first run SSGRL on your chosen dataset. C-Tran and SGRE each use a frozen SSGRL checkpoint from that dataset to generate training targets. At inference, each classifier runs on its own.

This release includes source code, configurations and launch scripts. Prepare the datasets and auxiliary files separately. Trained checkpoints are not included.

## Environment

Run all commands from the repository root. The Linux x86-64 GPU environment
uses Python 3.9.21, PyTorch 1.11.0, torchvision 0.12.0 and CUDA 11.3.
Conda installs the pip packages from [requirements.txt](requirements.txt).

```bash
conda env create -f environment.yml
conda activate glcl
```

If the matching PyTorch and torchvision builds are already installed, run
`python -m pip install -r requirements.txt`. Training from scratch may download
ImageNet weights for ResNet-101. To check the configuration without downloading
weights or reading images, run the following command.

```bash
python -m glcl.train.SSGRL_calibration --cfg job dataset=COCO
```

## Dataset preparation

The original project refers to
[HCP-MLR-PL](https://github.com/HCPLab-SYSU/HCP-MLR-PL) for dataset preparation.
Use category order, word vectors, and split files matching your experiment.
You need these files in addition to the images.

Place the COCO files in the following directories.

```text
data/COCO2014/
  images/train2014/
  images/val2014/
  annotations/instances_train2014.json
  annotations/instances_val2014.json
  annotations/category.json
  annotations/vectors.npy
```

`category.json` maps the 80 COCO category IDs (JSON string keys) to indices
`1..80`. `vectors.npy` contains 80 category word vectors in the same order.
SSGRL expects 300-dimensional input word vectors. Training labels are constructed
from the instance annotations.

For VG-200, use the following layout.

```text
data/VG/
  VG_100K/
  vg_200_vector.npy
  train_list_98k.txt
  test_list_10k.txt
  train_labels_200.json
  test_labels_200.json
```

Each image-list line contains an image filename. Label JSON files map those
filenames to lists of zero-based class indices `0..199`. The 200 word-vector rows
must follow the same class order. These filenames describe the existing loader
configuration. Supply the actual split files used for your protocol.

Set `COCO_ROOT` or `VG_ROOT`, edit `glcl/train/config/dataset/*.yaml`, or override
the roots on the command line. Derived annotation/vector paths follow the root.

```bash
python -m glcl.train.SSGRL_calibration dataset=COCO dataset.data_dir=/path/to/COCO2014
python -m glcl.train.SSGRL_calibration dataset=VG dataset.root=/path/to/VG
```

## Training GLCL

1. Train SSGRL with the dataset of interest.

```bash
bash scripts/train_ssgrl_glcl.sh dataset=COCO seed=9
```

2. Locate `checkpoint_best.pth` in the resulting `checkpoint/<run>/` directory.
   Replace the example path below with that file. Both downstream runs freeze
   the SSGRL parameters and update their own instance memory.

```bash
AUX=/path/to/ssgrl/checkpoint_best.pth
bash scripts/train_ctran_glcl.sh dataset=COCO seed=9 model.aux_model="$AUX"
bash scripts/train_sgre_glcl.sh dataset=COCO seed=9 model.aux_model="$AUX"
```

For VG-200, use `dataset=VG` for all three runs and select a VG-200 SSGRL
checkpoint. The launchers forward arguments to Hydra. See
[glcl/train/config](glcl/train/config) for the model-specific defaults.

## Evaluation

Select the launcher for the trained recognition model. Evaluation loads its
own weights and uses the same dataset layout as training. No auxiliary
checkpoint is required for C-Tran or SGRE evaluation.

```bash
bash scripts/train_ssgrl_glcl.sh dataset=COCO evaluate=true model.resume_model=/path/to/ssgrl/checkpoint_best.pth
bash scripts/train_ctran_glcl.sh dataset=COCO evaluate=true model.resume_model=/path/to/ctran/checkpoint_best.pth
bash scripts/train_sgre_glcl.sh dataset=COCO evaluate=true model.resume_model=/path/to/sgre/checkpoint_best.pth
```

Validation reports mAP, ACE, ECE and MCE as fractions. Calibration uses 15 bins.
Both data loaders drop the final incomplete batch. Keep the same batch size
when comparing runs. SSGRL evaluation also saves probabilities and binary
targets in `exp/output/<run>.npz`.

## Training curves and checkpoints

Each run writes its resolved configuration and validation metrics to
`exp/log/<run>.log`. Start TensorBoard from the repository root.

```bash
tensorboard --logdir exp/summary
```

The horizontal axis is the zero-based epoch. Each dashboard includes
`Loss`, `LR`, `Val_Loss`, `mAP`, `ACE`, `ECE` and `MCE`. LR is the rate used
for the last update of that epoch. Validation also records classwise mean
calibration errors and overall and classwise precision, recall and F1
with and without the top-three restriction.

| Training entry | Additional curves | Best checkpoint |
| --- | --- | --- |
| [SSGRL](glcl/train/SSGRL_calibration.py) | Loss_Base and Loss_Plus (weighted contrastive loss) | mAP |
| [C-Tran](glcl/train/CTran_calibration.py) | Total training loss equals the GLCL classification loss | mAP |
| [SGRE](glcl/train/SGRE_calibration.py) | Loss_Main, Loss_Aux and ema_mAP | ema_mAP |

SGRE logs raw mAP and validation loss from the ordinary model. Its calibration
and precision/recall metrics use the exponential moving average (EMA).

The default run saves every epoch and `checkpoint_best.pth` under
`checkpoint/<run>/`. Set `save_all_checkpoints=false` to retain just the
latest and best checkpoints. Loading `model.resume_model` restores weights
and available EMA parameters. Further training starts a fresh optimizer and
learning-rate schedule. If `start_epoch=0`, training continues from the next
saved epoch for the requested number of additional epochs. Use trusted files
with the same dataset, category order, architecture and memory sizes.

## Implementation

The three training files each contain their own model construction, training
loop and validation. [Common utilities](glcl/utils/util.py) initialize the
run, optimizer, loss and learning-rate scheduler. The YAML defaults follow
the individual training entries.

| Config | Optimizer | LR | Weight decay | Schedule | Epochs |
| --- | --- | --- | --- | --- | --- |
| [SSGRL](glcl/train/config/config.yaml) | Adam | 1e-5 | 0 | StepLR every 10 epochs, gamma 0.1 | 20 |
| [C-Tran](glcl/train/config/ctran_config.yaml) | AdamW | 5e-6 | 0.01 | StepLR every 3 epochs, gamma 0.5 | 20 |
| [SGRE](glcl/train/config/sgre_config.yaml) | AdamW | 1e-5 peak | 0.0001 | OneCycleLR per batch | 30 |

- [SSGRL](glcl/model/SSGRL.py) maintains a bank of 100 positive features per
  class and clusters training features into 10 prototypes per class. It
  recomputes the prototypes at epochs 5, 10 and 15 with the default settings.
  C-Tran rebuilds the prototypes at startup. SGRE reuses the saved prototypes
  when available.
- [GLCL label smoothing](glcl/utils/label_smoothing_glcl.py) distributes
  smoothing mass uniformly during the first five epochs. From epoch index 5,
  [FELCL and GCL](glcl/utils/label_smoothing_glcl.py) respectively attend to
  class-specific memory slots and propagate on a fixed graph of image and memory
  nodes. SSGRL builds its own [recognition graph](glcl/utils/dataloader.py)
  from training labels. The features used by GLCL precede that propagation.
- The temperature multiplies the scores before softmax. GLCL clips each binary
  target to [0, 1] after accumulating contributions from positive classes.
  Both branches and both memories receive equal weight in the classification
  loss. The frozen auxiliary model for downstream runs still updates its
  instance memory once per batch.

  ## Trained Models

We release representative trained model checkpoints for GLCL via [GitHub Releases](https://github.com/Lozity/GLCL/releases/tag/v1.0).

> **Note on reproducibility:** All results reported in the paper are averaged over three independent runs with random seeds `(9, 42, 123)`. The checkpoints provided below correspond to representative single-run models. Minor numerical variations relative to the three-run averages in the paper are expected due to single-seed variance and hardware/CUDA environment differences.

| Dataset | Backbone | Method | Checkpoint |
| :--- | :--- | :--- | :--- |
| MS-COCO | SSGRL | GLCL | [glcl_ssgrl_coco.pth](https://github.com/Lozity/GLCL/releases/download/v1.0/glcl_ssgrl_coco.pth) |
| MS-COCO | SGRE | GLCL | [glcl_sgre_coco.pth](https://github.com/Lozity/GLCL/releases/download/v1.0/glcl_sgre_coco.pth) |
| MS-COCO | C-Tran | GLCL | [glcl_ctran_coco.pth](https://github.com/Lozity/GLCL/releases/download/v1.0/glcl_ctran_coco.pth) |
| VG-200 | SSGRL | GLCL | [glcl_ssgrl_vg200.pth](https://github.com/Lozity/GLCL/releases/download/v1.0/glcl_ssgrl_vg200.pth) |

### Quick Evaluation with Released Checkpoints

1. Download the desired checkpoint(s) from the table above and place them under `checkpoints/`:
   ```text
   checkpoints/
   ├── glcl_ssgrl_coco.pth
   ├── glcl_sgre_coco.pth
   └── glcl_ctran_coco.pth
   ```
2. Run the evaluation script by specifying the checkpoint path (example for SSGRL on MS-COCO):
   ```bash
   python scripts/evaluate_ssgrl_reliability.py --checkpoint checkpoints/glcl_ssgrl_coco.pth
   ```

## Acknowledgments

We thank the authors of DCLR, [SSGRL](https://github.com/HCPLab-SYSU/SSGRL),
[C-Tran](https://github.com/QData/C-Tran) and [SGRE](https://github.com/jasonseu/SGRE)
for sharing their implementations. We also thank the
[HCP-MLR-PL](https://github.com/HCPLab-SYSU/HCP-MLR-PL) authors for their
dataset preparation resources.
