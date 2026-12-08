from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import AdaBoostRegressor
from sklearn.inspection import partial_dependence
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

TARGET = 'Y_N1_MEAN_RALT1000FT'
FEATURES = [
    'X_N1_MEAN_RALT200FT',
    'X_N1_TREND_10S_PER_S',
    'X_CAS_RALT200FT_KT',
    'X_GS_RALT200FT_KT',
    'X_ALTR_RALT200FT_FPM',
    'X_ALT_RALT200FT_FT',
    'X_SAT_RALT200FT_C',
    'X_WS_RALT200FT_KT',
    'X_WIND_ALONG_MH_RALT200FT_KT',
    'X_PTCH_RALT200FT_DEG',
    'X_AOA_RALT200FT_DEG',
    'X_VRTG_RALT200FT_G',
    'X_CAS_TREND_10S_KT_PER_S',
]

MODEL_ORDER = ['Huber Regression', 'AdaBoost', 'SVR']
MODEL_COLORS = {
    'Huber Regression': '#1f77b4',
    'AdaBoost': '#008C95',
    'SVR': '#B56A2D',
}


def build_models():
    return {
        'Huber Regression': HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=2000),
        'AdaBoost': AdaBoostRegressor(random_state=2026, n_estimators=300, learning_rate=0.05, loss='linear'),
        'SVR': Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR(C=100.0, epsilon=0.1, gamma='scale', kernel='rbf')),
        ]),
    }


# Use the same split configuration as the manuscript.
raw = pd.read_csv('data_4.csv')
raw.columns = raw.columns.astype(str).str.strip()
for col in FEATURES + [TARGET]:
    raw[col] = pd.to_numeric(raw[col], errors='coerce')
df = raw[FEATURES + [TARGET]].dropna().copy()
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=2026, shuffle=True
)

FITTED = {}
for name in MODEL_ORDER:
    model = clone(build_models()[name])
    model.fit(X_train, y_train)
    FITTED[name] = model

# Best model: same selection rule as manuscript (R2 Test descending, RMSE ascending).
metrics = []
for name in MODEL_ORDER:
    model = FITTED[name]
    yhat_train = model.predict(X_train)
    yhat_test = model.predict(X_test)
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    metrics.append({
        'Model': name,
        'R2 Test': r2_score(y_test, yhat_test),
        'RMSE Test': np.sqrt(mean_squared_error(y_test, yhat_test)),
        'R2 Train': r2_score(y_train, yhat_train),
        'RMSE Train': np.sqrt(mean_squared_error(y_train, yhat_train)),
        'MAE Test': mean_absolute_error(y_test, yhat_test),
    })
metrics = pd.DataFrame(metrics)
BEST_MODEL = metrics.sort_values(['R2 Test', 'RMSE Test'], ascending=[False, True]).iloc[0]['Model']
print('Best model for PDP+ICE:', BEST_MODEL)

# Select the two most influential inputs for the reviewer-style figure.
if hasattr(FITTED[BEST_MODEL], 'coef_'):
    coeff = np.abs(np.asarray(FITTED[BEST_MODEL].coef_)).ravel()
    top2 = [FEATURES[i] for i in np.argsort(coeff)[-2:][::-1]]
else:
    top2 = list(FEATURES[:2])

feature_alias = {top2[0]: 'X1', top2[1]: 'X2'}

# Use a clean manuscript look.
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'axes.linewidth': 0.8,
    'axes.titlesize': 18,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
})

out_dir = Path('Q2_Final_Q1_Figures_v8_70_30/figures')
out_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
fig.suptitle('PDP + ICE: X1 and X2', fontsize=18, y=0.98)

for ax, feature in zip(axes, top2):
    pdp = partial_dependence(
        FITTED[BEST_MODEL], X_train, features=[feature], kind='average', grid_resolution=70
    )
    ice = partial_dependence(
        FITTED[BEST_MODEL], X_train, features=[feature], kind='individual', grid_resolution=70
    )

    grid = np.asarray(pdp['grid_values'][0], dtype=float)
    ice_lines = np.asarray(ice['individual'][0], dtype=float)
    avg = np.asarray(pdp['average'][0], dtype=float)

    for sample_line in ice_lines:
        ax.plot(grid, sample_line, color='#d9d9d9', linewidth=0.8, alpha=0.7)
    ax.plot(grid, avg, color=MODEL_COLORS[BEST_MODEL], linewidth=2.8, label='PDP')
    ax.axhline(0.0, color='#666666', lw=0.9, ls='--', alpha=0.9)

    ax.set_title(f'PDP + ICE: {feature_alias[feature]}')
    ax.set_xlabel(feature_alias[feature])
    ax.set_ylabel('Prediction')
    ax.grid(True, alpha=0.25)
    ax.legend(loc='upper right', frameon=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(out_dir / 'Figure_08_PDP_ICE_X1_X2.png', dpi=600, bbox_inches='tight', pad_inches=0.08)
fig.savefig(out_dir / 'Figure_08_PDP_ICE_X1_X2.pdf', bbox_inches='tight', pad_inches=0.08)
fig.savefig(out_dir / 'Figure_08_PDP_ICE_X1_X2.svg', bbox_inches='tight', pad_inches=0.08)

print('Saved:', out_dir / 'Figure_08_PDP_ICE_X1_X2.png')
if 'agg' not in mpl.get_backend().lower():
    plt.show()
