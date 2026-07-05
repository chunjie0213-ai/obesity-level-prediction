# ============================================================================
# 5.4 LEAF-WISE GRADIENT BOOSTING MODEL (LightGBM)
# Obesity Dataset — Multi-Class Classification
# ============================================================================
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import lightgbm as lgb

# ============================================================================
# STEP 1: LOAD & PREPARE DATA
# ============================================================================
df = pd.read_csv(r"C:\Users\Koh Huai Yu\Downloads\DS Assignment\ObesityDataSet_raw_and_data_sinthetic.csv")

# Drop columns as required
df = df.drop(columns=['Weight', 'Height', 'SMOKE'])

print("=" * 65)
print("DATASET AFTER DROPPING Weight, Height, SMOKE")
print("=" * 65)
print(f"Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Columns: {df.columns.tolist()}\n")

# ============================================================================
# STEP 2: ENCODE CATEGORICAL VARIABLES
# ============================================================================
label_encoders = {}
cat_cols = df.select_dtypes(include='object').columns.tolist()
cat_cols = [c for c in cat_cols if c != 'NObeyesdad']   # exclude target

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Encode target
target_le = LabelEncoder()
df['NObeyesdad'] = target_le.fit_transform(df['NObeyesdad'])
class_names = target_le.classes_

print("Target Classes:")
for i, c in enumerate(class_names):
    print(f"  {i} → {c}")

# ============================================================================
# STEP 3: TRAIN / TEST SPLIT  (80% train | 20% test)
# ============================================================================
X = df.drop(columns=['NObeyesdad'])
y = df['NObeyesdad']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set : {X_train.shape[0]} samples")
print(f"Testing set  : {X_test.shape[0]} samples")

# ============================================================================
# STEP 4: PARAMETER TUNING — RandomizedSearchCV
# ============================================================================
print("\n" + "=" * 65)
print("PARAMETER TUNING — RandomizedSearchCV")
print("=" * 65)

param_grid = {
    'num_leaves'      : list(range(20, 150)),      # tree complexity
    'max_depth'       : list(range(5, 20)),        # depth limit
    'learning_rate'   : [0.01, 0.03, 0.05, 0.07, 0.09],
    'n_estimators'    : list(range(200, 1201, 50)),
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'subsample'       : [0.6, 0.7, 0.8, 0.9, 1.0],
}

lgbm_base = lgb.LGBMClassifier(
    objective='multiclass',
    random_state=42,
    verbose=-1
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

random_search = RandomizedSearchCV(
    estimator=lgbm_base,
    param_distributions=param_grid,
    n_iter=50,
    scoring='accuracy',
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

random_search.fit(X_train, y_train)

best_params = random_search.best_params_
best_cv_score = random_search.best_score_

print(f"\nBest Cross-Validation Accuracy : {best_cv_score * 100:.2f}%")
print("\nBest Parameters Found:")
for k, v in sorted(best_params.items()):
    print(f"  {k:<22}: {v}")

# ============================================================================
# STEP 5: PARAMETER TUNING SUMMARY TABLE
# ============================================================================
param_ranges = {
    'colsample_bytree': '[0.6, 0.7, 0.8, 0.9, 1.0]',
    'learning_rate'   : '[0.01, 0.03, 0.05, 0.07, 0.09]',
    'max_depth'       : 'Random integer between 5 – 19',
    'n_estimators'    : 'Random integer between 200 – 1200',
    'num_leaves'      : 'Random integer between 20 – 149',
    'subsample'       : '[0.6, 0.7, 0.8, 0.9, 1.0]',
}

print("\n" + "=" * 65)
print("PARAMETER TUNING SUMMARY TABLE")
print("=" * 65)
print(f"{'Parameter':<22} {'Search Range / Values':<38} {'Best Value'}")
print("-" * 65)
for param, search_range in param_ranges.items():
    best_val = best_params.get(param, 'N/A')
    print(f"{param:<22} {search_range:<38} {best_val}")
print("-" * 65)
print(f"{'Cross-validation score':<22} {'':38} {best_cv_score*100:.2f}%")

# ============================================================================
# STEP 6: TRAIN FINAL MODEL WITH BEST PARAMETERS
# ============================================================================
best_lgbm = lgb.LGBMClassifier(
    objective='multiclass',
    random_state=42,
    verbose=-1,
    **best_params
)

best_lgbm.fit(X_train, y_train)

# ============================================================================
# STEP 7: EVALUATE MODEL
# ============================================================================
y_pred = best_lgbm.predict(X_test)

test_accuracy  = accuracy_score(y_test, y_pred)
train_accuracy = accuracy_score(y_train, best_lgbm.predict(X_train))

print("\n" + "=" * 65)
print("LightGBM MODEL PERFORMANCE")
print("=" * 65)
print(f"Training Accuracy : {train_accuracy * 100:.2f}%")
print(f"Testing Accuracy  : {test_accuracy  * 100:.2f}%")
print(f"\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=class_names))

# ============================================================================
# STEP 8: CONFUSION MATRIX PLOT
# ============================================================================
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap='Blues', colorbar=True, xticks_rotation=45)
ax.set_title('LightGBM — Confusion Matrix\n(Obesity Dataset)',
             fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('lgbm_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: lgbm_confusion_matrix.png")

# ============================================================================
# STEP 9: FEATURE IMPORTANCE PLOT
# ============================================================================
feature_importance = pd.DataFrame({
    'Feature'   : X.columns,
    'Importance': best_lgbm.feature_importances_
}).sort_values('Importance', ascending=True)

colors = ['#e74c3c' if i >= len(feature_importance) - 3 else '#3498db'
          for i in range(len(feature_importance))]

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(feature_importance['Feature'], feature_importance['Importance'],
               color=colors, edgecolor='white', height=0.6)

for bar, val in zip(bars, feature_importance['Importance']):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            str(int(val)), va='center', fontsize=9, fontweight='bold')

ax.set_title('LightGBM — Feature Importance\n(Obesity Dataset)',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Importance Score', fontsize=11, fontweight='bold')
ax.set_ylabel('Feature', fontsize=11, fontweight='bold')
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.spines[['top', 'right']].set_visible(False)

top_patch   = plt.Rectangle((0, 0), 1, 1, fc='#e74c3c', label='Top 3 Features')
other_patch = plt.Rectangle((0, 0), 1, 1, fc='#3498db', label='Other Features')
ax.legend(handles=[top_patch, other_patch], loc='lower right', fontsize=9)

plt.tight_layout()
plt.savefig('lgbm_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: lgbm_feature_importance.png")

# ============================================================================
# STEP 10: TRAIN vs TEST ACCURACY BAR CHART
# ============================================================================
fig, ax = plt.subplots(figsize=(6, 5))

metrics = ['Training Accuracy', 'Testing Accuracy']
values  = [train_accuracy * 100, test_accuracy * 100]
bar_colors = ['#2ecc71', '#3498db']

bars = ax.bar(metrics, values, color=bar_colors, width=0.45,
              edgecolor='white', linewidth=1.2)

for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f'{val:.2f}%', ha='center', fontsize=11, fontweight='bold')

ax.set_ylim(0, 110)
ax.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
ax.set_title('LightGBM — Training vs Testing Accuracy\n(Obesity Dataset)',
             fontsize=12, fontweight='bold', pad=12)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('lgbm_accuracy_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: lgbm_accuracy_comparison.png")

print("\n" + "=" * 65)
print("LightGBM MODELING COMPLETE")
print("=" * 65)
print(f"  Best CV Score    : {best_cv_score * 100:.2f}%")
print(f"  Train Accuracy   : {train_accuracy * 100:.2f}%")
print(f"  Test Accuracy    : {test_accuracy  * 100:.2f}%")