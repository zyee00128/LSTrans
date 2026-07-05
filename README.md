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

### Datasets and Checkpoints
* The teacher model was pre-trained on the CODE-15 dataset, which can be downloaded from:
(https://zenodo.org/records/4916206) 
* The pre-trained backbones are available on [Hugging Face], which can be downloaded from:
(https://huggingface.co/KAZABANA/Foundation-Models-for-ECG-classification/tree/main).
* The checkpoints of the teacher model, which can be downloaded from: Anonymous url
<!-- (https://huggingface.co/Zoe11111/Multimodel4Heart/tree/main) -->

---

## ⚙️ Model Architecture

<p align="center">
  <img src="LSTrans_framework.png" alt="LSTrans Architecture" width="85%">
</p>
<p align="center"><em>Figure 1: Overall architecture of the proposed LSTrans framework.</em></p>

---

## 📂 Repository Structure

```directory
LSTrans4BIBM/
├── datasets/              # Model architectures for ablation experiment
│   ├── idea.md
│   ├── lsnet_ablation.py
│   └── model_ablation.py
├── data_processing/       # Dataset preprocessing pipeline (ignore)
├── model/                 # Model architectures
│   ├── Lora_layer_default.py
│   ├── lsnet_se.py
│   ├── ska_ecg.py
│   └── model_code_degault.py
├── pipeline/              # Pipeline for pretrain and fine-tuning
│   ├── pipeline_ft_ecg.py
│   └── pipeline_pretrain_ecg.py
├── tools/                 # Tools for the experient
│   ├── datacollection.py  # Dataset loader pipeline
│   ├── evalution.py
│   ├── pytorchtools.py
│   └── visualization.py
├── run_visualization.py
├── main_ecg.py
├── main(_auto1/_auto2).sh
├── picture of the paper
├── requirements.txt
└── README.md
