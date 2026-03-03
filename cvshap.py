import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, GroupKFold
from sklearn.cluster import FeatureAgglomeration
from scipy.stats import spearmanr
from xgboost import XGBRegressor
import shap
import warnings
warnings.filterwarnings('ignore')

# ── Column Names ───────────────────────────────────────────────────────────────
index_names   = ['unit_id', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names  = [f'sensor_{i}' for i in range(1, 22)]
col_names     = index_names + setting_names + sensor_names

# ── Load Data ──────────────────────────────────────────────────────────────────
train = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, names=col_names)

# ── Add RUL ────────────────────────────────────────────────────────────────────
max_cycles         = train.groupby('unit_id')['time_cycles'].max().reset_index()
max_cycles.columns = ['unit_id', 'max_cycle']
train              = train.merge(max_cycles, on='unit_id', how='left')
train['RUL']       = train['max_cycle'] - train['time_cycles']
train              = train.drop('max_cycle', axis=1)

# ── Clip RUL ───────────────────────────────────────────────────────────────────
train['RUL'] = train['RUL'].clip(upper=125)

# ── Drop Constant Columns ──────────────────────────────────────────────────────
const_cols  = [c for c in train.columns if train[c].std() < 0.0001]
train_clean = train.drop(columns=const_cols)

# ── Define Features & Target ───────────────────────────────────────────────────
exclude_cols = ['unit_id', 'time_cycles', 'RUL']
features     = [c for c in train_clean.columns if c not in exclude_cols]

X      = train_clean[features]
y      = train_clean['RUL']
groups = train_clean['unit_id']

print(f'Dataset  : {X.shape[0]} samples, {X.shape[1]} features')
print(f'Features : {features}')

gkf = GroupKFold(n_splits=5)

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS — PURE FEATURE SELECTION ONLY
# ══════════════════════════════════════════════════════════════════════════════

def get_top_n_rf(X_fit, y_fit, n):
    """
    Supervised — Random Forest feature importance.
    Pure RF importance score to rank features.
    """
    m   = RandomForestRegressor(random_state=42)
    m.fit(X_fit, y_fit)
    imp = pd.Series(m.feature_importances_, index=X_fit.columns)
    return imp.nlargest(n).index.tolist()

def get_top_n_xgb(X_fit, y_fit, n):
    """
    Supervised — XGBoost feature importance.
    Pure XGB importance score to rank features.
    """
    m   = XGBRegressor(random_state=42)
    m.fit(X_fit, y_fit)
    imp = pd.Series(m.feature_importances_, index=X_fit.columns)
    return imp.nlargest(n).index.tolist()

def get_top_n_rf_shap(X_fit, y_fit, n, n_samples=100):
    """
    Supervised — RF + SHAP feature selection.
    Fit RF on full data. Randomly sample 100 instances for SHAP explanation.
    Rank features by mean |SHAP value| across sampled instances.
    """
    m = RandomForestRegressor(random_state=42)
    m.fit(X_fit, y_fit)

    X_sample    = X_fit.sample(n=n_samples, random_state=42)
    explainer   = shap.TreeExplainer(m)
    shap_values = explainer.shap_values(X_sample)
    mean_shap   = pd.Series(np.abs(shap_values).mean(axis=0), index=X_fit.columns)
    return mean_shap.nlargest(n).index.tolist()

def get_top_n_xgb_shap(X_fit, y_fit, n, n_samples=100):
    """
    Supervised — XGB + SHAP feature selection.
    Fit XGB on full data. Randomly sample 100 instances for SHAP explanation.
    Rank features by mean |SHAP value| across sampled instances.
    """
    m = XGBRegressor(random_state=42)
    m.fit(X_fit, y_fit)

    X_sample    = X_fit.sample(n=n_samples, random_state=42)
    explainer   = shap.TreeExplainer(m)
    shap_values = explainer.shap_values(X_sample)
    mean_shap   = pd.Series(np.abs(shap_values).mean(axis=0), index=X_fit.columns)
    return mean_shap.nlargest(n).index.tolist()

def get_top_n_fa(X_fit, n):
    """
    Unsupervised — Feature Agglomeration.
    Cluster all features. Compute variance per feature (pure unsupervised,
    no labels used). Rank ALL features globally by variance across all
    clusters. Select top-n from this global ranking.
    """
    fa         = FeatureAgglomeration(n_clusters=n)
    fa.fit(X_fit)
    cluster_df = pd.DataFrame({
        'feature' : X_fit.columns,
        'cluster' : fa.labels_,
        'variance': X_fit.var().values
    })
    top_feats  = cluster_df.nlargest(n, 'variance')['feature'].tolist()
    return top_feats

def get_top_n_hvgs(X_fit, n):
    """
    Unsupervised — Highly Variable Feature Selection.
    Coefficient of Variation = std / |mean|. Pure unsupervised score.
    """
    cv_score = X_fit.std() / (X_fit.mean().abs() + 1e-8)
    return cv_score.nlargest(n).index.tolist()

def get_top_n_spearman(X_fit, y_fit, n):
    """
    Filter — Spearman Correlation with target.
    Pure statistical filter, no model involved.
    """
    scores = {f: abs(spearmanr(X_fit[f], y_fit)[0]) for f in X_fit.columns}
    return pd.Series(scores).nlargest(n).index.tolist()

def cv_r2_rf(feats, X_data, y_data, grps):
    """5-Fold GroupKFold CV R² — evaluation only (RF)."""
    scores = cross_val_score(
        RandomForestRegressor(random_state=42),
        X_data[feats], y_data,
        cv=gkf, groups=grps, scoring='r2', n_jobs=-1
    )
    return scores.mean(), scores.std()

def cv_r2_xgb(feats, X_data, y_data, grps):
    """5-Fold GroupKFold CV R² — evaluation only (XGB)."""
    scores = cross_val_score(
        XGBRegressor(random_state=42),
        X_data[feats], y_data,
        cv=gkf, groups=grps, scoring='r2', n_jobs=-1
    )
    return scores.mean(), scores.std()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — SELECT TOP 5 FROM FULL FEATURE SET
# STEP 2 — REMOVE #1 FEATURE, RE-FIT ON REDUCED SET, SELECT TOP 4
# ══════════════════════════════════════════════════════════════════════════════

methods = ['Random Forest', 'XGBoost', 'RF-SHAP', 'XGB-SHAP', 'FA', 'HVGS', 'Spearman']
records = []

for method in methods:
    print(f'\n{"─"*60}')
    print(f'  {method}')
    print(f'{"─"*60}')

    # ── STEP 1 : top 5 from full set ──────────────────────────────────────────
    if method == 'Random Forest':
        top5 = get_top_n_rf(X, y, 5)
    elif method == 'XGBoost':
        top5 = get_top_n_xgb(X, y, 5)
    elif method == 'RF-SHAP':
        top5 = get_top_n_rf_shap(X, y, 5)
    elif method == 'XGB-SHAP':
        top5 = get_top_n_xgb_shap(X, y, 5)
    elif method == 'FA':
        top5 = get_top_n_fa(X, 5)
    elif method == 'HVGS':
        top5 = get_top_n_hvgs(X, 5)
    elif method == 'Spearman':
        top5 = get_top_n_spearman(X, y, 5)

    # ── CV on top 5 ───────────────────────────────────────────────────────────
    if method in ['XGBoost', 'XGB-SHAP']:
        mean5, std5 = cv_r2_xgb(top5, X, y, groups)
    else:
        mean5, std5 = cv_r2_rf(top5, X, y, groups)

    print(f'\n  Top 5 (full set)    : {top5}')
    print(f'  CV R² (top 5)       : {mean5:.4f} ± {std5:.4f}')

    # ── STEP 2 : remove rank-1 feature, re-fit on reduced set ─────────────────
    best_feat = top5[0]
    X_reduced = X.drop(columns=[best_feat])

    print(f'\n  Removed feature     : {best_feat}')
    print(f'  Reduced set size    : {X_reduced.shape[1]} features')

    if method == 'Random Forest':
        top4 = get_top_n_rf(X_reduced, y, 4)
    elif method == 'XGBoost':
        top4 = get_top_n_xgb(X_reduced, y, 4)
    elif method == 'RF-SHAP':
        top4 = get_top_n_rf_shap(X_reduced, y, 4)
    elif method == 'XGB-SHAP':
        top4 = get_top_n_xgb_shap(X_reduced, y, 4)
    elif method == 'FA':
        top4 = get_top_n_fa(X_reduced, 4)
    elif method == 'HVGS':
        top4 = get_top_n_hvgs(X_reduced, 4)
    elif method == 'Spearman':
        top4 = get_top_n_spearman(X_reduced, y, 4)

    # ── CV on top 4 ───────────────────────────────────────────────────────────
    if method in ['XGBoost', 'XGB-SHAP']:
        mean4, std4 = cv_r2_xgb(top4, X_reduced, y, groups)
    else:
        mean4, std4 = cv_r2_rf(top4, X_reduced, y, groups)

    print(f'\n  Top 4 (reduced set) : {top4}')
    print(f'  CV R² (top 4)       : {mean4:.4f} ± {std4:.4f}')

    records.append({
        'method'  : method,
        'mean5'   : mean5,
        'std5'    : std5,
        'top5'    : top5,
        'removed' : best_feat,
        'mean4'   : mean4,
        'std4'    : std4,
        'top4'    : top4,
    })

# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE — 4 COLUMNS
# ══════════════════════════════════════════════════════════════════════════════
summary_rows = []
for r in records:
    top5_str = ', '.join(r['top5'])
    top4_str = ', '.join(r['top4'])
    cv5_str  = f'{r["mean5"]:.4f}'
    summary_rows.append({
        'Method'        : r['method'],
        'CV5_Accuracy'  : cv5_str,
        'Top5_Features' : top5_str,
        'Top4_Features' : top4_str,
    })

summary_df = pd.DataFrame(summary_rows)

# ── Console Print ──────────────────────────────────────────────────────────────
print(f'\n{"═"*120}')
print(f'{"SUMMARY TABLE":^120}')
print(f'{"═"*120}')
print(f'  {"Method":<16} {"CV5 Accuracy":>14}   {"Top 5 Features":<52} {"Top 4 Features"}')
print(f'  {"─"*115}')
for _, row in summary_df.iterrows():
    print(f'  {row["Method"]:<16} {row["CV5_Accuracy"]:>14}   {row["Top5_Features"]:<52} {row["Top4_Features"]}')
print(f'{"═"*120}')

# ── Save to CSV ────────────────────────────────────────────────────────────────
summary_df.to_csv('result.csv', index=False)

print(f'\n{"─"*50}')
print(f'{"Saved to result.csv":^50}')
print(f'{"─"*50}')
print(summary_df.to_string(index=False))
print(f'{"─"*50}')
