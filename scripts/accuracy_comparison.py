# ============================================================================
# ACCURACY COMPARISON BAR CHART — All 4 Models (Train vs Test)
# ============================================================================
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

models = ['Decision Tree', 'Random Forest', 'XGBoost', 'LightGBM']

train_accuracy = [97.04, 100.00, 100.00, 100.00]  # DT, RF, XGB, LGBM
test_accuracy  = [73.52,  87.23,  84.16,  86.52]  # DT, RF, XGB, LGBM

x     = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

bars_train = ax.bar(x - width/2, train_accuracy,
                    width, label='Training Accuracy',
                    color='#3498db', edgecolor='white', linewidth=1.2)

bars_test  = ax.bar(x + width/2, test_accuracy,
                    width, label='Testing Accuracy',
                    color='#2ecc71', edgecolor='white', linewidth=1.2)

# Value labels on bars
for bar in bars_train:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f'{bar.get_height():.2f}%',
            ha='center', fontsize=9.5, fontweight='bold', color='#2c3e50')

for bar in bars_test:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f'{bar.get_height():.2f}%',
            ha='center', fontsize=9.5, fontweight='bold', color='#2c3e50')

ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_title('Training vs Testing Accuracy Comparison Across All Models\n(Obesity Dataset)',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.set_ylim(60, 110)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
ax.legend(fontsize=11, loc='upper left', framealpha=0.9)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: accuracy_comparison.png")