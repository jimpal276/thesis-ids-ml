# ML-based IDS Robustness Study

**Code Repository for Graduate Thesis Project**  
*Evaluating Robustness and Decision Stability of Machine Learning-based Intrusion Detection Systems under Data Corruption*

Author: Pallas Dimitrios  
Institution: Collège de Paris - IST  
Academic Year: 2025-2026

## 🎯 Project Overview

This repository contains the complete experimental codebase for evaluating the robustness of machine learning-based intrusion detection systems (IDS) under various data corruption scenarios. The study implements a dual experimental approach combining controlled dataset experiments with real-world validation using Wazuh SIEM and Splunk analytics.

### Research Objectives

- **Primary:** Assess the robustness of ML models (Random Forest, Logistic Regression, Linear SVM) under data corruption
- **Secondary:** Measure decision stability and business impact through False Negative Rate (FNR) analysis
- **Validation:** Real-world testing in production SIEM environment (Wazuh + Splunk)

### Key Contributions

- Comprehensive robustness evaluation framework for ML-based IDS
- Dual validation approach: controlled experiments + real-world deployment
- Business-oriented security metrics (missed alerts analysis)
- Production-ready Splunk queries for operational validation

## 📊 Experimental Methodology

### Dataset
- **Primary:** CIC-IDS2017 (Thursday Web Attacks + Friday DDoS subsets)
- **Split:** 64% training / 16% validation / 20% testing
- **Class balancing:** Balanced subsample weighting for attack detection

### Data Corruption Scenarios

1. **Label Poisoning:** Symmetric label flipping at rates: 1%, 3%, 5%, 10%
2. **Feature Noise:** Gaussian noise at relative scales: 2%, 5%, 10%, 20%

### Models Evaluated
- Random Forest (n_estimators=300, balanced_subsample)
- Logistic Regression (liblinear solver, balanced weighting)
- Linear SVM (C=1.0, balanced weighting)

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
pip or conda package manager
```

### Installation
```bash
# Clone or download the repository
cd thesis_code

# Install dependencies
pip install -r requirements.txt
```

### Data Preparation
```bash
# Create data directory and place CIC-IDS2017 CSV files:
mkdir -p data/
# Required files:
# - Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
# - Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

### Running Experiments

#### Individual Model Training
```bash
# Random Forest experiments
python src/run_lab_rf.py

# Logistic Regression experiments  
python src/run_lab_lr.py

# Linear SVM experiments
python src/run_lab_svm.py
```

#### Business Impact Analysis
```bash
# Generate missed alerts reports and visualizations
python src/alerts_analysis.py
```

#### Publication Plots
```bash
# Create publication-quality comparison plots
python src/analysis.py
```

## 📁 Repository Structure


thesis_code/
├── src/                           # Source code
│   ├── run_lab_rf.py             # Random Forest experiments
│   ├── run_lab_lr.py             # Logistic Regression experiments
│   ├── run_lab_svm.py            # Linear SVM experiments
│   ├── alerts_analysis.py        # Business impact analysis
│   └── analysis.py               # Publication plots generation
├── splunk/                       # Real-world validation
│   └── splunk_queries.md         # Production SPL queries
├── results_reference/            # Reference experimental outputs
├── docs/                        # Documentation
├── requirements.txt             # Python dependencies
└── README.md                   # This file


## 📈 Key Results

### Baseline Performance (FNR)
- **Random Forest:** 0.000499 (best baseline performance)
- **Logistic Regression:** 0.017894 
- **Linear SVM:** 0.017587

### Robustness Findings
- **Random Forest** shows superior robustness to both corruption types
- **Label poisoning** generally causes more severe degradation than feature noise
- **Critical threshold:** >5% label poisoning significantly impacts all models
- **Business impact:** Random Forest maintains <50 additional missed alerts even under 10% corruption

## 🔧 Real-world Validation

### Wazuh + Splunk Integration
The splunk/ directory contains production-tested SPL queries for:

- Data ingestion verification
- Alert severity analysis
- Feature extraction for ML models
- Baseline model training with historical telemetry
- Real-time anomaly detection
- Experimental phase performance comparison

### Deployment Notes
- Queries validated in production Splunk environment
- Wazuh SIEM integration for live threat detection
- Model threshold (0.02) empirically optimized for operational use

## 📋 Output Files

### Metrics (CSV)
- results/metrics_{model_name}.csv - Complete experimental metrics
- results/alerts_offline_{model_name}.csv - Business-oriented missed alerts analysis

### Visualizations (PNG, 300 DPI)
- Model-specific FNR progression plots
- Cross-model baseline comparison
- Business impact visualizations
- Publication-ready comparison plots

## 🔬 Reproducibility

### Fixed Random State
All experiments use `random_state=42` for full reproducibility of:
- Train/validation/test splits (stratified)
- Label poisoning sample selection
- Feature noise generation
- Model initialization

### Validation
Expected baseline FNR values are documented in source code comments. Any significant deviation indicates setup issues.

## 📚 Academic Context

This work contributes to cybersecurity research by:

1. **Bridging the gap** between controlled ML experiments and operational security deployments
2. **Providing actionable insights** for SOC teams on model reliability under adversarial conditions
3. **Establishing benchmarks** for IDS robustness evaluation in production environments

## ⚠️ Important Notes

### Data Privacy
- CIC-IDS2017 dataset used under academic license
- No personally identifiable information processed
- Synthetic feature corruption for controlled experimentation

### Limitations
- Single random seed experiments (acknowledged limitation)
- Specific to network intrusion detection domain
- Binary classification focus (attack vs. benign)

## 📄 Citation

If you use this code or methodology in your research, please cite:


Pallas, D. (2026). Evaluating Robustness and Decision Stability of Machine Learning-based 
Intrusion Detection Systems under Data Corruption. Graduate Thesis, Collège de Paris - IST.


## 📞 Contact

Pallas Dimitrios 
Graduate Student, Collège de Paris - IST  
Email: jimpal276@gmail.com



*This repository represents the complete computational work for a graduate thesis project in cybersecurity and machine learning. All code is provided for academic and research purposes.*
