# Equity Sniper – Reference Implementation

This repository provides the reference Python implementation for the study:

**The "Equity Sniper" Protocol: A Precision-Optimised Framework for Predicting Extreme Alpha Moves via Precursor Signals**

The code reproduces the ML model training and testing environment.

## Contents
- `equity_sniper_pipeline.py` – ML model Training-Testing code

## Data Availability
The dataset used in this study is publicly available on **Kaggle** due to size constraints.

**Kaggle Dataset:** https://www.kaggle.com/datasets/dharamgami/dataset-to-execute-equity-sniper-protocol

- Market: National Stock Exchange (NSE), India  
- Period: 2011–2025  
- Universe: 2,000+ equities  
- Format: `.parquet`

The dataset is already adjusted for corporate actions, liquidity filtering, and purged labeling.

## Requirements
Python 3.9+

Required packages:
`numpy`, `pandas`, `lightgbm`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `pyarrow`

## Usage
1. Download the dataset from Kaggle  
2. Update file paths at the top of `equity_sniper_pipeline.py`  
3. Run:
```
python equity_sniper_pipeline.py
```

## Reproducibility
- All random seeds are fixed  
- Validation data is strictly out-of-sample  
- No retraining or tuning is performed on validation periods  

## Scope
This code is provided for academic replication only. It is not a trading system and does not model transaction costs or execution slippage.

## License
This project is released under the MIT License.
