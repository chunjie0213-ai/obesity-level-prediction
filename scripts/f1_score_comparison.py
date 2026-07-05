import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

models = ['Decision Tree', 'Random Forest', 'XGBoost', 'LightGBM']

macro_f1 = [0.7333, 0.8744, 0.8356, 0.8658]

x     = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

bars_macro    = ax.bar(x - width/2, [v * 100 for v in macro_f1],
                       width, label='Macro F1-Score',
                       color='#9b59b6', edgecolor='white', linewidth=1.2)



for bar in bars_macro:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f'{bar.get_height():.2f}%',
            ha='center', fontsize=9.5, fontweight='bold', color='#2c3e50')



ax.set_ylabel('F1-Score (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_title('F1-Score Comparison Across All Models\n(Obesity Dataset)',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.set_ylim(60, 100)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
ax.legend(fontsize=11, loc='upper left', framealpha=0.9)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('f1_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: f1_comparison.png")