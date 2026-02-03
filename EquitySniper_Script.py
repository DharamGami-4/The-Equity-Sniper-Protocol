#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sniper Model Training Pipeline
------------------------------
Paper: A Two-Stage Hybrid Model for Stock Breakout Detection
Description: This script handles data loading, LightGBM training, academic metric evaluation,
             and simplified ledger simulation for the Sniper strategy.
"""

import os
import gc
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, average_precision_score, matthews_corrcoef,
    f1_score, precision_recall_curve, auc, brier_score_loss, confusion_matrix
)
from scipy.stats import ks_2samp

# ==========================================
# 1. GLOBAL CONFIGURATION
# ==========================================
SEED = 42
np.random.seed(SEED)

# PATHS (Configuration)
# [CHANGE 1]: Converted absolute path to relative path for GitHub
INPUT_FILE = os.path.join('data', 'Master_Data_Labeled_Purged5030-26.parquet')

# [CHANGE 2]: Converted absolute path to relative path for GitHub
# Preserved your specific folder structure 'F12/temp' inside a 'results' folder
OUTPUT_DIR = os.path.join('results', 'F12', 'temp')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# DATES
TRAIN_END_DATE = '2020-12-31'
TEST_END_DATE  = '2022-12-31'
VAL_START_DATE = '2023-01-01'

# ML PARAMS
N_MODELS = 10
NEG_RATIO = 10 

# Tuning Parameters
BEST_PARAMS = {
    'objective': 'binary',
    'metric': 'average_precision',
    'boosting_type': 'gbdt',
    'deterministic': True,
    
    # SYSTEM
    'n_jobs': 1,
    'verbosity': -1,
    'seed': SEED,
    'feature_fraction_seed': SEED,
    'bagging_seed': SEED,
    'drop_seed': SEED, 
    
    # Architecture
    'learning_rate': 0.05,        
    'n_estimators': 3000,         
    'num_leaves': 80,             
    'max_depth': 8,               
    
    # Statistical Significance
    'min_child_samples': 40,      
    
    # Feature Visibility
    'colsample_bytree': 1,     
    'subsample': 0.85,            
    
    # Regularization
    'reg_alpha': 0.5,             
    'reg_lambda': 0.5,            
    'scale_pos_weight': 2        
}

DROP_COLS_STRICT = [
    'SYMBOL', 'MTIMESTAMP', 'CH_SYMBOL', 'CH_TIMESTAMP', 'CH_SERIES', 
    'CA', 'Regime', 'TARGET', 
    'OPEN', 'HIGH', 'LOW', 'CLOSE', 'VWAP', 'TURNOVER', 
    'NO_TRADES', 'DELIV_QTY', 'DELIV_PERC', 'Value_per_Trade',
    'CLOSE_ORIGINAL', 'Total_Trades'
]

# STRATEGY PARAMS
SNIPER_THRESH = 0.81


# ==========================================
# 2. STAGE 1: TRAINING
# ==========================================
def train_model():
    """
    Loads data, trains the LightGBM ensemble, and generates predictions.
    """
    print("\n" + "="*60)
    print(f"STAGE 1: TRAINING (SEED {SEED})")
    print("="*60)
    
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        print("Please ensure the parquet file is in the 'data' folder.")
        return None, None, None

    print("--- 1. Loading PURGED Data (30-DAY TARGET) ---")
    df = pd.read_parquet(INPUT_FILE)
    df['MTIMESTAMP'] = pd.to_datetime(df['MTIMESTAMP'])
    
    # Ensure CLOSE exists for Log Return calc later
    if 'CLOSE' not in df.columns:
        print("CRITICAL WARNING: 'CLOSE' column missing! Backtest will fail.")
    
    # [Precursors]
    feature_cols = [
        # === A. THE MACRO STRUCTURE (Composites) ===
        'Gov_Decay',              # The Brake (Maturity Governor)

        # === B. THE MICRO SNIPERS (Raw Core Signals) ===
        # Quality & Filter
        'Feat_SNR_Price',         # The MVP (Smoothness)
        'Feat_Sortino_Proxy',     # Risk-Free Gain
        'Feat_Efficiency_Ratio',  # Trend Cleanliness
        
        # Smart Volume (The Secret Weapons)
        'Feat_Liq_Quality_ROC5',  # Acceleration of Liquidity
        'Feat_Liq_Quality',       # Base Liquidity
        
        # Interactions
        'Int_Alpha_Eff',
        'Int_Sortino_Squeeze',
        
        # Risk Specifics
        'Feat_Vol_Squeeze',       # Compression
        'Feat_Downside_Risk',     # Safety
        
        # Momentum Details
        'Feat_RS_21',             # Keep for short-term burst detection
        'Feat_RS_63'              # Keep for trend confirmation
    ]
    
    # Sanity Check: Remove any duplicates
    feature_cols = list(set(feature_cols))
    
    print(f"Training on {len(feature_cols)} Hybrid Features (Macro + Micro)")
    print(f"Features: {feature_cols}")

    # Splits
    mask_train = df['MTIMESTAMP'] <= TRAIN_END_DATE
    mask_test  = (df['MTIMESTAMP'] > TRAIN_END_DATE) & (df['MTIMESTAMP'] <= TEST_END_DATE)
    mask_val   = df['MTIMESTAMP'] >= VAL_START_DATE
    
    X_train_all = df.loc[mask_train, feature_cols]
    y_train_all = df.loc[mask_train, 'TARGET']
    
    X_test = df.loc[mask_test, feature_cols]
    y_test = df.loc[mask_test, 'TARGET']

    # ======================================================
    # ADD: TEST SET PREDICTIONS (OUT-OF-TIME)
    # ======================================================
    print("\n--- Generating TEST Set Predictions ---")
      
    df_val = df[mask_val].copy().reset_index(drop=True)
    X_val = df_val[feature_cols]
    y_val = df_val['TARGET']
    
    print(f"\n--- 2. Training {N_MODELS} Models ---")
    pos_idx = y_train_all[y_train_all == 1].index
    neg_idx = y_train_all[y_train_all == 0].index
    
    models = []
    for i in range(N_MODELS):
        iter_seed = SEED + i
        np.random.seed(iter_seed)
        
        n_neg_sample = len(pos_idx) * NEG_RATIO
        sample_neg = np.random.choice(neg_idx, size=n_neg_sample, replace=False)
        train_idx = np.concatenate([pos_idx, sample_neg])
        np.random.shuffle(train_idx)
        
        dtrain = lgb.Dataset(X_train_all.loc[train_idx], label=y_train_all.loc[train_idx])
        dtest  = lgb.Dataset(X_test, label=y_test, reference=dtrain)
        
        iter_params = BEST_PARAMS.copy()
        iter_params['seed'] = iter_seed
        iter_params['feature_fraction_seed'] = iter_seed
        iter_params['bagging_seed'] = iter_seed
        
        model = lgb.train(
            iter_params, dtrain, valid_sets=[dtest],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        models.append(model)
        print(f"Model {i+1} trained (Seed {iter_seed}).")
        
    print("\n--- 3. Generating Predictions ---")
    
    # Validation Predictions
    final_preds = np.zeros(len(X_val))
    for model in models:
        final_preds += model.predict(X_val)
    final_preds /= N_MODELS
    df_val['Sniper_Score'] = final_preds
    
    # Test Predictions
    test_preds = np.zeros(len(X_test))
    for model in models:
        test_preds += model.predict(X_test)
    test_preds /= N_MODELS
    df_test = df.loc[mask_test].copy().reset_index(drop=True)
    df_test['Sniper_Score'] = test_preds
    
    # -------------------------------------------------------------------
    # [UPDATE]: Save ONLY the Features used for Training + Metadata
    # -------------------------------------------------------------------
    out_path = os.path.join(OUTPUT_DIR, 'Validation_Results.csv')
    
    # Define exact columns to keep
    keep_cols = ['SYMBOL', 'MTIMESTAMP', 'TARGET', 'Sniper_Score', 'VWAP', 'Total_Trades']
    keep_cols += feature_cols
    
    df_val[keep_cols].to_csv(out_path, index=False)
    print(f"Clean Validation File ({len(keep_cols)} columns) saved to: {out_path}")

    # -------------------------------------------------------------------
    # [ADD THIS]: PRINT & SAVE FEATURE GAIN
    # -------------------------------------------------------------------
    print("\n" + "="*40)
    print("FEATURE IMPORTANCE (GAIN)")
    print("="*40)
    
    imp_df = pd.DataFrame({
        'Feature': models[0].feature_name(),
        'Gain': models[0].feature_importance(importance_type='gain')
    }).sort_values(by='Gain', ascending=False).reset_index(drop=True)
    
    print(imp_df)
    
    imp_df.to_csv(os.path.join(OUTPUT_DIR, 'Feature_Importance_Gain.csv'), index=False)
    # -------------------------------------------------------------------

    return df_val, df_test, models[0]


# ==========================================
# 3. STAGE 2: ACADEMIC METRICS
# ==========================================
def generate_academic_metrics(df):
    """
    Calculates and prints performance metrics (AUC, Lift, Brier, etc.).
    """
    print("\n" + "="*60)
    print("STAGE 2: ACADEMIC METRICS AUDIT")
    print("="*60)
    
    y_true = df['TARGET']
    y_prob = df['Sniper_Score']
    y_pred = (y_prob >= SNIPER_THRESH).astype(int)
    
    roc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)
    
    base_rate = y_true.mean()
    model_precision = y_true[y_pred==1].mean() if y_pred.sum() > 0 else 0
    lift = model_precision / base_rate if base_rate > 0 else 0
    
    winners = y_prob[y_true == 1]
    losers = y_prob[y_true == 0]
    ks_stat, _ = ks_2samp(winners, losers)
    
    brier = brier_score_loss(y_true, y_prob)

    print(f"1. AUC-ROC Score:         {roc:.4f} (Benchmark > 0.70)")
    print(f"2. PR-AUC Score:          {pr_auc:.4f} (Benchmark > 0.30)")
    print(f"3. MCC Score:             {mcc:.4f} (At Thresh {SNIPER_THRESH})")
    print(f"4. Lift Score:            {lift:.2f}x (Vs Random)")
    print(f"5. KS Statistic:          {ks_stat:.4f} (Separation)")
    print(f"   Brier Score:           {brier:.4f} (Calibration)")


# ==========================================
# 4. STAGE 3: PLOTTING (BIG 6)
# ==========================================
def generate_plots(df, model, prefix="VAL"):
    """
    Generates Feature Importance, KDE, PR Curve, and Lift Chart.
    """
    print("\n" + "="*60)
    print("STAGE 3: GENERATING GRAPHS")
    print("="*60)
    
    # Fig 1: Feature Importance
    plt.figure(figsize=(10, 8))
    lgb.plot_importance(model, max_num_features=15, importance_type='gain', height=0.5, title='Figure 1: Physics-Based Feature Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'{prefix}_Fig1_Feature_Importance.png'))
    plt.close()

    # Fig 2: KDE
    plt.figure(figsize=(10, 6))
    sns.kdeplot(df[df['TARGET']==1]['Sniper_Score'], fill=True, color='green', label='Winners', clip=(0,1))
    sns.kdeplot(df[df['TARGET']==0]['Sniper_Score'], fill=True, color='red', label='Losers', clip=(0,1))
    plt.title('Figure 2: Model Score Separation')
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, f'{prefix}_Fig2_Score_Distribution.png'))
    plt.close()

    # Fig 3: PR Curve
    precision, recall, _ = precision_recall_curve(df['TARGET'], df['Sniper_Score'])
    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, marker='.', label='Sniper Model')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Figure 3: Precision-Recall Curve')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, f'{prefix}_Fig3_PR_Curve.png'))
    plt.close()

    # Fig 4: Lift Chart
    df_lift = df.copy()
    df_lift['bin'] = pd.qcut(df_lift['Sniper_Score'], q=100, labels=False, duplicates='drop')
    lift_data = df_lift.groupby('bin')['TARGET'].mean() / df_lift['TARGET'].mean()
    plt.figure(figsize=(10, 6))
    plt.plot(lift_data.index, lift_data.values, color='purple')
    plt.title('Figure 4: Cumulative Lift by Percentile')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, f'{prefix}_Fig4_Lift_Chart.png'))
    plt.close()
    
    print("Figures 1-4 Saved.")


def print_precision_table(df, label):
    print("\n" + "="*80)
    print(f"FULL PRECISION-RECALL TABLE ({label})")
    print("="*80)
    print(f"{'Threshold':<10} | {'Trades':<8} | {'Precision %':<12} | {'Recall %':<10} | {'Winners'}")
    print("-" * 80)

    total_winners = df['TARGET'].sum()
    thresholds = np.arange(0.50, 0.99, 0.01)

    for thresh in thresholds:
        subset = df[df['Sniper_Score'] >= thresh]
        n_trades = len(subset)
        if n_trades < 5:
            continue

        n_wins = subset['TARGET'].sum()
        precision = (n_wins / n_trades) * 100
        recall = (n_wins / total_winners) * 100 if total_winners > 0 else 0

        print(f"{thresh:<10.2f} | {n_trades:<8} | {precision:6.2f}%         | {recall:6.2f}%         | {n_wins}")

    print("-" * 80)


def plot_precision_recall_vs_threshold(df, output_dir, label="VAL"):
    y_true = df['TARGET'].values
    y_prob = df['Sniper_Score'].values

    thresholds = np.linspace(0.01, 0.99, 99)
    precision_list = []
    recall_list = []

    total_positives = y_true.sum()

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)

        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / total_positives if total_positives > 0 else np.nan

        precision_list.append(precision)
        recall_list.append(recall)

    plt.figure(figsize=(9, 5))
    plt.plot(thresholds, precision_list, label='Precision', linewidth=2)
    plt.plot(thresholds, recall_list, label='Recall', linewidth=2)

    plt.xlabel('Probability Threshold')
    plt.ylabel('Metric Value')
    plt.title(f'Precision & Recall vs Threshold ({label})')
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_path = os.path.join(output_dir, f'{label}_Precision_Recall_vs_Threshold.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[OK] Precision–Recall vs Threshold plot saved -> {save_path}")


def plot_precision_elasticity(df_test, df_val, output_dir):
    thresholds = np.arange(0.50, 0.99, 0.01)

    def compute_precision_series(df):
        precisions = []
        for t in thresholds:
            preds = df['Sniper_Score'] >= t
            if preds.sum() < 5:
                precisions.append(np.nan)
            else:
                precisions.append(df.loc[preds, 'TARGET'].mean())
        return np.array(precisions)

    prec_test = compute_precision_series(df_test)
    prec_val  = compute_precision_series(df_val)

    elast_test = np.gradient(prec_test, thresholds)
    elast_val  = np.gradient(prec_val, thresholds)

    plt.figure(figsize=(10, 5))
    plt.plot(thresholds, elast_test, label='TEST Set', linewidth=2)
    plt.plot(thresholds, elast_val, label='Validation Set', linewidth=2)

    for t in [0.75, 0.90, 0.95]:
        plt.axvline(t, linestyle='--', alpha=0.3)

    plt.axhline(0, color='black', linewidth=1, alpha=0.4)

    plt.xlabel('Probability Threshold')
    plt.ylabel('Precision Elasticity  d(Precision)/d(Threshold)')
    plt.title('Precision Elasticity vs Threshold (Stability Diagnostic)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Precision_Elasticity_vs_Threshold.png'))
    plt.close()

    print("[OK] Precision Elasticity chart saved.")


# ==========================================================
# SIMPLIFIED UNCONSTRAINED LEDGER for OOS Validation
# ==========================================================
def run_simplified_ledger(df, threshold, output_dir):
    print("\n" + "="*60)
    print(f"GENERATING SIMPLIFIED LEDGER (Threshold {threshold})")
    print("Logic: Unconstrained Entry | Exit @ -15% (Hard) or 30 Days")
    print("="*60)

    # 1. Prepare Data
    df = df.sort_values(['SYMBOL', 'MTIMESTAMP']).copy()
    
    # [CORRECTION]: CLOSE is already Log Return. No transformation needed.
    df['Log_Ret'] = df['CLOSE'].fillna(0.0)

    # 2. Filter Signals
    signals = df[df['Sniper_Score'] >= threshold].copy()
    print(f"Found {len(signals)} trade signals to process...")

    # Group full data for fast lookups
    df_grouped = df.groupby('SYMBOL')
    
    ledger_data = []
    
    # Constants
    STOP_LOSS_PCT = -15.0
    # Calculate the Log-Space Stop Level
    STOP_LOSS_LOG = np.log(1 + (STOP_LOSS_PCT / 100)) # ≈ -0.1625
    MAX_DAYS = 30

    # 3. Simulate Trades
    for idx, row in signals.iterrows():
        symbol = row['SYMBOL']
        entry_date = row['MTIMESTAMP']
        
        # Get future data for this symbol ONLY
        try:
            symbol_data = df_grouped.get_group(symbol)
            # Slice strictly > Entry Date and take next 30 sessions
            future_data = symbol_data[symbol_data['MTIMESTAMP'] > entry_date].head(MAX_DAYS)
        except KeyError:
            continue

        if future_data.empty:
            continue

        cum_log_ret = 0.0
        exit_date = future_data.iloc[-1]['MTIMESTAMP'] # Default: Last day of data
        exit_reason = "Time Exit (30 Days)"            # Default: Time
        final_ret_pct = 0.0
        
        stop_hit = False
        
        # Path Simulation Loop
        for _, f_row in future_data.iterrows():
            # Simply Add the daily log return (CLOSE) to cumulative
            cum_log_ret += f_row['Log_Ret']
            
            # CHECK STOP LOSS
            if cum_log_ret <= STOP_LOSS_LOG:
                exit_date = f_row['MTIMESTAMP']
                exit_reason = "Stop Loss (-15%)"
                
                # Force return to exactly -15% (Execution at Stop Level)
                final_ret_pct = STOP_LOSS_PCT 
                stop_hit = True
                break
        
        # If Stop was NOT hit, calculate actual Time-Exit return
        if not stop_hit:
            # Convert cumulative log return back to simple percentage
            final_ret_pct = (np.exp(cum_log_ret) - 1) * 100

        ledger_data.append({
            'SYMBOL': symbol,
            'Entry_Date': entry_date,
            'Exit_Date': exit_date,
            'Return_Pct': final_ret_pct,
            'Exit_Reason': exit_reason,
            'Sniper_Score': row['Sniper_Score']
        })

    # 4. Save Results
    ledger_df = pd.DataFrame(ledger_data)
    
    if not ledger_df.empty:
        # Calculate Summary Stats for Console
        Target = (ledger_df['Return_Pct'] >= 50).sum()
        SL_hit= (ledger_df['Return_Pct'] <= -15).sum()
        Positive_trade= (ledger_df['Return_Pct'] >= 0).sum()
        print(f"\n--- Results for Threshold {threshold} ---")
        print(f"Total Trades: {len(ledger_df)}")
        print(f"Target Hit: {Target}")
        print(f"SL_hit: {SL_hit}")
        print(f"Trades with positive returns: {Positive_trade}")
        
        # Save to CSV
        file_name = f'Simplified_Ledger_Thresh_{threshold}.csv'
        save_path = os.path.join(output_dir, file_name)
        ledger_df.to_csv(save_path, index=False)
        print(f"Saved: {save_path}")
    else:
        print("No trades generated.")


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    df_val_results, df_test_results, model = train_model()
    
    if df_val_results is not None:
        print("\n" + "="*70)
        print("ACADEMIC METRICS — TEST SET (OUT-OF-TIME)")
        print("="*70)
        generate_academic_metrics(df_test_results)
        generate_plots(df_test_results, model, prefix="TEST")

        print("\n" + "="*70)
        print("ACADEMIC METRICS — VALIDATION SET (FINAL)")
        print("="*70)
        generate_academic_metrics(df_val_results)
        generate_plots(df_val_results, model, prefix="VAL")
        
        plot_precision_elasticity(df_test=df_test_results, df_val=df_val_results, output_dir=OUTPUT_DIR)
        
        print_precision_table(df_test_results, "TEST SET (OUT-OF-TIME)")
        print_precision_table(df_val_results, "VALIDATION SET")
        
        plot_precision_recall_vs_threshold(df_test_results, OUTPUT_DIR, label="TEST")
        plot_precision_recall_vs_threshold(df_val_results, OUTPUT_DIR, label="VAL")

        run_simplified_ledger(df_val_results, threshold=SNIPER_THRESH, output_dir=OUTPUT_DIR)
        

    print("\nFULL PIPELINE COMPLETE.")
