# PDS-Net

This repository provides the implementation code, model configuration, and evaluation scripts for **PDS-Net: A Prior-Guided Dual-Stream Segmentation Network for Unstructured Road Scene Recognition in Open-Pit Mines**.

The implementation is based on [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) v1.2.2.

## Repository Structure

```text
PDS-Net/
├── configs/
│   └── pdsnet_openpit.py
├── models/
│   ├── __init__.py
│   ├── log_hrnet.py
│   └── pds_head.py
└── tools/
    ├── train.py
    └── test.py

Environment

The code was developed with:

Python 3.x
PyTorch
MMSegmentation v1.2.2
MMEngine
MMCV
Please install MMSegmentation v1.2.2 and its required dependencies following the official MMSegmentation installation guide.
