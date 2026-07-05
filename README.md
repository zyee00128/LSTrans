# LSTrans: Efficient Knowledge Transfer for Lightweight and Automated ECG Classification

[![Pytorch](https://img.shields.io/badge/PyTorch-v1.12+-EE4C2C.svg?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Conference](https://img.shields.io/badge/BIBM-2026-brightgreen.svg?style=flat-square)](https://ieeebibm.org/)

This is the official PyTorch implementation of **LSTrans** (LSTrans: Efficient Knowledge Transfer for Lightweight and Automated ECG Classification).

---

## 📌 Overview

`LSTrans` is a novel Transformer-based framework designed for `Automated Electrocardiogram Classification`. 

### Key features:
* Refactored 1D-LSNet for ECG Analysis
* Interleaved Architecture for Feature Synergy.
* Exploration of Diverse Distillation Strategies.

### datasets
* The teacher model was pre-trained on the CODE-15 dataset, which can be downloaded from:
(https://zenodo.org/records/4916206) 
* The pre-trained backbones are available on [Hugging Face], which can be downloaded from:
(https://huggingface.co/KAZABANA/Foundation-Models-for-ECG-classification/tree/main).

---

## ⚙️ Model Architecture

<p align="center">
  <img src="LSTrans_framework.pdf" alt="LSTrans Architecture" width="85%">
</p>
<p align="center"><em>Figure 1: Overall architecture of the proposed LSTrans framework.</em></p>

---

## 📂 Repository Structure

```directory
LSTrans4BIBM/
├── configs/             # Configuration files (.yaml or .json)
├── datasets/            # Dataset loaders and preprocessing scripts
│   ├── __init__.py
│   └── dataset_loader.py
├── models/              # Model architectures
│   ├── __init__.py
│   ├── lstrans.py       # Core LSTrans model implementation
│   └── baselines.py     # Benchmark models for comparison
├── utils/               # Utility functions (metrics, loss, logging)
├── docs/                # Figures and supplemental files
├── train.py             # Script for model training
├── test.py              # Script for model evaluation
├── requirements.txt     # Python environment dependencies
└── README.md
