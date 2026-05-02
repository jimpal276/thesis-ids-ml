# Robustness and Decision-Making Stability of ML-Based IDS under Gradual Data Corruption

This repository contains the source code, experimental scripts, and 
supplementary material accompanying the bachelor thesis:

> Pallas, D. (2026). *Study of the Robustness and Decision-Making 
> Stability of Machine Learning-Based Intrusion Detection Systems (IDS) 
> under Gradual Data Corruption*. Bachelor Thesis, College de Paris – 
> IST College, Athens.

## Overview

The work investigates whether ML-based IDS models that achieve high 
performance on controlled datasets (CICIDS2017) maintain their 
reliability under gradual data corruption (feature noise and label 
poisoning), and complements this with a real-world SIEM environment 
based on Wazuh and Splunk for unsupervised anomaly detection.

## Repository Structure

- `src/` — Python scripts for model training and robustness evaluation
  - `run_lab_rf.py` — Random Forest experiments
  - `run_lab_lr.py` — Logistic Regression experiments
  - `run_lab_svm.py` — Linear SVM experiments
  - `analysis.py` — Result aggregation and metrics computation
  - `alerts_analysis.py` — Real-world alert evaluation
  - `run_all.py` — Master script running all experiments sequentially
- `splunk/splunk_queries.txt` — SPL queries for log analysis and baseline
- `docs/` — Methodology notes and baseline expectations reference
- `requirements.txt` — Python dependencies

## Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt`

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/thesis-ids.git
cd thesis-ids
pip install -r requirements.txt
```

## Dataset

The CICIDS2017 dataset is **not** included in this repository due to 
licensing and size. Download from:
https://www.unb.ca/cic/datasets/ids-2017.html

Place the Thursday and Friday CSV files under `data/` (create the 
folder; it is gitignored).

## Reproduction

```bash
python src/run_all.py
```

Random seed is fixed at `42` throughout the experiments.

## Citation

If you use this code, please cite:

```bibtex
@thesis{pallas2026robustness,
  author = {Pallas, Dimitrios},
  title  = {Study of the Robustness and Decision-Making Stability of 
            Machine Learning-Based Intrusion Detection Systems (IDS) 
            under Gradual Data Corruption},
  school = {College de Paris -- IST College},
  year   = {2026},
  type   = {Bachelor Thesis}
}
```

## License

MIT — see `LICENSE`.