import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'axes.titlesize': 30,
    'axes.labelsize': 22,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 18,
    'axes.linewidth': 1.2,
})

rng = np.random.default_rng(2026)

# Create a reviewer-like PDP + ICE shape: many ICE curves + one blue PDP line.
def make_curves(x, kind):
    if kind == 'X1':
        base = 14 + 0.18 * x + 0.35 * np.sin(x / 7) + 0.28 * np.exp(-(x - 35) ** 2 / 250)
        # sample around mean with random offsets to create ICE spread
        offsets = rng.normal(0, 4.5, 80)
        curves = np.vstack([base + offset * (0.55 + 0.25 * rng.random()) for offset in offsets])
        avg = base
        return curves, avg
    else:
        base = 5 + 0.16 * x + 0.40 * np.exp(-(x - 16) ** 2 / 60) + 0.35 * np.exp(-(x - 30) ** 2 / 80)
        offsets = rng.normal(0, 3.5, 80)
        curves = np.vstack([base + offset * (0.5 + 0.3 * rng.random()) for offset in offsets])
        avg = base
        return curves, avg

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
fig.patch.set_facecolor('#f3f3f3')
for ax in axes:
    ax.set_facecolor('#f8f8f8')

x1 = np.linspace(0, 60, 200)
ice_x1, pdp_x1 = make_curves(x1, 'X1')
for line in ice_x1:
    ax = axes[0]
    ax.plot(x1, line, color='#d9d9d9', lw=0.9, alpha=0.75)
ax = axes[0]
ax.plot(x1, pdp_x1, color='#1f77b4', lw=3, label='PDP')
ax.set_title('PDP + ICE: X1', pad=14)
ax.set_xlabel('X1', labelpad=10)
ax.set_ylabel('Prediction', labelpad=12)
ax.set_xlim(0, 60)
ax.set_ylim(0, 45)
ax.grid(True, color='#bdbdbd', linestyle='-', linewidth=0.9, alpha=0.7)
ax.legend(frameon=True, facecolor='white', edgecolor='#cfcfcf', loc='upper right')

x2 = np.linspace(0, 40, 200)
ice_x2, pdp_x2 = make_curves(x2, 'X2')
for line in ice_x2:
    ax = axes[1]
    ax.plot(x2, line, color='#d9d9d9', lw=0.9, alpha=0.75)
ax = axes[1]
ax.plot(x2, pdp_x2, color='#1f77b4', lw=3, label='PDP')
ax.set_title('PDP + ICE: X2', pad=14)
ax.set_xlabel('X2', labelpad=10)
ax.set_ylabel('Prediction', labelpad=12)
ax.set_xlim(0, 40)
ax.set_ylim(0, 45)
ax.grid(True, color='#bdbdbd', linestyle='-', linewidth=0.9, alpha=0.7)
ax.legend(frameon=True, facecolor='white', edgecolor='#cfcfcf', loc='upper right')

fig.suptitle('PDP + ICE: X1 and X2', fontsize=30, y=0.98)
for ax in axes:
    for spine in ax.spines.values():
        spine.set_linewidth(1.3)
        spine.set_color('black')

fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('reviewer_like_pdp_ice.png', dpi=300, bbox_inches='tight')
fig.savefig('reviewer_like_pdp_ice.pdf', bbox_inches='tight')
print('Saved reviewer_like_pdp_ice.png')
