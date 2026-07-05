# ============================================================================
# AUC SCORE COMPARISON BAR CHART — All 4 Models
# ============================================================================
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

models = ['Decision Tree', 'Random Forest', 'XGBoost', 'LightGBM']

auc_scores = [85.20, 98.03, 95.01, 97.97]
# ============================================================================

bar_colors = ['#e74c3c', '#2ecc71', '#e67e22', '#3498db']

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(models, auc_scores,
              color=bar_colors,
              edgecolor='white',
              linewidth=1.5,
              width=0.5)

# Value labels on top of each bar
for bar, val in zip(bars, auc_scores):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f'{val:.2f}%',
            ha='center', fontsize=12, fontweight='bold')

# Reference line at AUC = 90%
ax.axhline(y=90, color='grey', linestyle=':', linewidth=1.5, alpha=0.8)
ax.text(3.42, 90.15, 'AUC = 90% threshold',
        fontsize=9, color='grey', style='italic')

ax.set_ylim(80, 102)
ax.set_ylabel('AUC (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_title('AUC Score Comparison Across All Models\n(Obesity Dataset)',
             fontsize=14, fontweight='bold', pad=15)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('auc_bar_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: auc_bar_comparison.png")