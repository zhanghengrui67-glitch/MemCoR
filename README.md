# ReCamo: Intra-Image State Memory Replay for Camouflaged Object Detection

Official repository for **ReCamo: Intra-Image State Memory Replay for Camouflaged Object Detection**.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-red)
![Backbone](https://img.shields.io/badge/Backbone-SAM2-green)
![Code](https://img.shields.io/badge/Code-Coming%20Soon-orange)

## Overview

ReCamo is an intra-image state memory replay framework 
that adapts SAM2 to single-image camouflaged object 
detection (COD).

The proposed framework consists of three key components:

- **Structured Camouflage-State Memory (SCSM)**
- **Camouflage-State Replay Adapter (CSRA)**
- **Conflict-Guided Anchor Correction (CGAC)**

ReCamo constructs structured memory directly from the 
current image, selectively replays camouflage-state 
evidence into the SAM2 encoder, and corrects inconsistent 
predictions through conflict-guided residual refinement.

## Prediction Maps

The prediction maps on four COD benchmark datasets 
(CAMO, CHAMELEON, COD10K, and NC4K) are available 
for evaluation and comparison.

| Method | Datasets | Prediction Maps |
| :---: | :---: | :---: |
| ReCamo | CAMO, CHAMELEON, COD10K, NC4K | [Google Drive](https://drive.google.com/file/d/1digjDM4nVq1CYisO9pJZjpBevZfNGuMU/view) |

## Release Plan

- [x] Prediction maps
- [ ] Source code
- [ ] Pretrained model weights
- [ ] Training and evaluation instructions
- [ ] Citation

The source code and pretrained model weights will be 
publicly released upon acceptance of the paper.

## Acknowledgements

Our work is built upon [SAM 2](https://github.com/facebookresearch/sam2)
and [PySODMetrics](https://github.com/lartpang/PySODMetrics).
We sincerely thank the authors for their excellent work.

## Contact

For questions or suggestions, please contact:

fazhanyang@cumt.edu.cn
