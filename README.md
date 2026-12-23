# MemCoR: Memory-Guided Evidence Integration and Competitive Refinement for Camouflaged Object Detection

Research repository for **MemCoR**, a visual state-space framework for camouflaged object detection (COD).

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch 2.3.1](https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C)
![VMamba-S backbone](https://img.shields.io/badge/Backbone-VMamba--S-2E8B57)

**Authors** · Fazhan Yang, Hengrui Zhang, Jiansheng Qian, Xingge Guo, and Wenhui Wang

## Overview

Camouflaged objects often share local textures with their surroundings, and their boundaries can be difficult to trace. MemCoR extracts features from three resolutions of the same RGB image with a shared VMamba-S encoder, then reconstructs the object mask through progressive semantic and spatial refinement.

- **Spatial Memory-Guided Evidence Fusion (SMEF)** initializes cross-scale recurrence with spatial recurrent states and selectively writes back scale-specific deviations.
- **Competitive Foreground–Background Prototype (CFBP)** models dependencies among image-specific prototypes within each class and contrasts foreground and background contexts to refine ambiguous features.
- **Boundary- and Uncertainty-Aware Dynamic Sampling (BUDS)** uses boundary cues and prediction uncertainty to control sampling offsets during feature reconstruction and final mask refinement.

## Prediction Maps

| Method | Benchmarks | Download |
| --- | --- | --- |
| MemCoR | CAMO, CHAMELEON, COD10K, and NC4K |[ Link pending ](https://drive.google.com/drive/folders/11hRoi6YXlrYNG-RxvOLnRBYDHUYJl4Ox?usp=drive_link)|

## Release

- Source code and trained MemCoR checkpoint
- Prediction maps for the four COD benchmarks
- Training and evaluation instructions
- Paper link and citation

<!-- Add verified release links next to each item as it becomes available. -->

<details>
<summary>Installation, training, and evaluation</summary>

The commands below use the Linux reference environment with Python 3.10, PyTorch 2.3.1, and an NVIDIA GPU. Install a CUDA toolkit with `nvcc` matching the PyTorch CUDA build. Run the commands from the project root once the code and data are available locally.

```bash
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./models/encoders/selective_scan
```

Arrange images and masks in paired `image/` and `mask/` directories with matching filename stems. Keep the validation split separate from the four benchmark test sets.

```text
data/COD/
├── train/{image,mask}/
├── val/{image,mask}/
└── test/
    ├── CAMO/{image,mask}/
    ├── CHAMELEON/{image,mask}/
    ├── COD10K/{image,mask}/
    └── NC4K/{image,mask}/
```

For fresh training, place the VMamba-S initialization checkpoint at `checkpoints/vssmsmall_dp03_ckpt_epoch_238.pth` or pass its location to `--backbone_path`. The training script saves the checkpoint with the lowest validation MAE as `best.pth`.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_cammem.py \
  --model statecod_v3 --zoom_variant enhanced --zoom_memory_size 14 \
  --data_path data/COD --train_dir train --val_dir val \
  --backbone_path checkpoints/vssmsmall_dp03_ckpt_epoch_238.pth \
  --save_dir outputs/MemCoR --epochs 50 --img_size 448 \
  --batch_size 2 --accumulation_steps 4 --seed 1024 --auto_resume
```

Evaluate with the trained MemCoR checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 evaluation_cammem.py \
  --checkpoint outputs/MemCoR/best.pth --data_path data/COD/test \
  --datasets CAMO CHAMELEON COD10K NC4K --result_path results/MemCoR \
  --protocol cod --e_measure max
```

For the MemCoR paper's metrics, read `M`, `Fbw`, `Sm`, and `maxEm` from `legacy_metrics.csv`. These columns report MAE, weighted F-measure, S-measure, and maximum E-measure.

</details>

## Acknowledgements

MemCoR uses [VMamba](https://github.com/MzeroMiko/VMamba) as its encoder and builds on components from [Samba](https://github.com/Jia-hao999/Samba). We use [PySODMetrics](https://github.com/lartpang/PySODMetrics) for evaluation. We thank the authors for sharing their implementations.

## Contact

For questions about MemCoR, please contact Xingge Guo at [3775@cumt.edu.cn](mailto:3775@cumt.edu.cn).

