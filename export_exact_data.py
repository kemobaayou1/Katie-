#!/usr/bin/env python3
"""
EXPORT EXACT DATA SPLITS USED FOR 78.6% ACCURACY
================================================

This script exports:
1. The exact training set (56 samples)
2. The exact test set (14 samples)
3. The 150 features used for Naive Bayes
4. Sample predictions and probabilities
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, roc_auc_score

print("="*80)
print("EXPORTING EXACT DATA SPLITS & RESULTS")
print("="*80)

# Load data
data = pd.read_csv("cleanData.csv", index_col=0)
y = data['PPMI_COHORT']
X = data.drop('PPMI_COHORT', axis=1)

# Convert labels
y = y.map({0: 'Control', 1: 'PD'})

print(f"\n✓ Loaded cleanData.csv")
print(f"  Total samples: {len(data)}")
print(f"  Total features: {len(X.columns)}")

# Split with EXACT same parameters used for 78.6% results
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✓ Split completed (seed=42, test_size=0.2)")
print(f"  Training: {len(X_train)} samples")
print(f"  Testing: {len(X_test)} samples")

# ============================================================
# EXPORT 1: TRAINING SET
# ============================================================

train_data = X_train.copy()
train_data['PPMI_COHORT'] = y_train
train_data.to_csv('EXACT_train_set.csv')

print(f"\n✅ Exported: EXACT_train_set.csv")
print(f"   Shape: {train_data.shape}")
print(f"   Samples: {len(train_data)}")
print(f"   PD: {(y_train == 'PD').sum()}, Control: {(y_train == 'Control').sum()}")

# ============================================================
# EXPORT 2: TEST SET
# ============================================================

test_data = X_test.copy()
test_data['PPMI_COHORT'] = y_test
test_data.to_csv('EXACT_test_set.csv')

print(f"\n✅ Exported: EXACT_test_set.csv")
print(f"   Shape: {test_data.shape}")
print(f"   Samples: {len(test_data)}")
print(f"   PD: {(y_test == 'PD').sum()}, Control: {(y_test == 'Control').sum()}")

print(f"\n📋 Test set sample IDs:")
for idx, (sample_id, label) in enumerate(zip(test_data.index, y_test)):
    print(f"   {idx+1}. {sample_id} → {label}")

# ============================================================
# EXPORT 3: NAIVE BAYES - SELECTED 150 FEATURES
# ============================================================

selector_nb = SelectKBest(f_classif, k=150)
X_train_nb = selector_nb.fit_transform(X_train, y_train)
X_test_nb = selector_nb.transform(X_test)

# Get selected feature names
selected_features_nb = X_train.columns[selector_nb.get_support()].tolist()

# Save selected features with scores
pd.DataFrame({
    'Feature_ID': selected_features_nb,
    'F_Score': selector_nb.scores_[selector_nb.get_support()]
}).sort_values('F_Score', ascending=False).to_csv('NB_selected_150_features.csv', index=False)

print(f"\n✅ Exported: NB_selected_150_features.csv")
print(f"   Features: {len(selected_features_nb)}")
print(f"   Top 10 features: {selected_features_nb[:10]}")

# Save training data with only selected features
train_nb = pd.DataFrame(X_train_nb, index=X_train.index, columns=selected_features_nb)
train_nb['PPMI_COHORT'] = y_train
train_nb.to_csv('NB_train_set_150_features.csv')

print(f"\n✅ Exported: NB_train_set_150_features.csv")

# Save test data with only selected features
test_nb = pd.DataFrame(X_test_nb, index=X_test.index, columns=selected_features_nb)
test_nb['PPMI_COHORT'] = y_test
test_nb.to_csv('NB_test_set_150_features.csv')

print(f"✅ Exported: NB_test_set_150_features.csv")

# ============================================================
# EXPORT 4: PREDICTIONS & PROBABILITIES
# ============================================================

# Train Naive Bayes
nb = GaussianNB()
nb.fit(X_train_nb, y_train)
nb_pred = nb.predict(X_test_nb)
nb_proba = nb.predict_proba(X_test_nb)

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, min_samples_split=4, 
                           min_samples_leaf=2, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)

# Create predictions DataFrame
predictions_df = pd.DataFrame({
    'Sample_ID': X_test.index,
    'True_Label': y_test.values,
    'NB_Prediction': nb_pred,
    'NB_Probability_Control': nb_proba[:, 0],
    'NB_Probability_PD': nb_proba[:, 1],
    'NB_Correct': (nb_pred == y_test).astype(int),
    'RF_Prediction': rf_pred,
    'RF_Probability_Control': rf_proba[:, 0],
    'RF_Probability_PD': rf_proba[:, 1],
    'RF_Correct': (rf_pred == y_test).astype(int)
})

predictions_df.to_csv('EXACT_predictions_and_probabilities.csv', index=False)

print(f"\n✅ Exported: EXACT_predictions_and_probabilities.csv")
print(f"\n{'='*80}")
print("SAMPLE-BY-SAMPLE PREDICTIONS (14 Test Samples)")
print('='*80)
print(predictions_df.to_string(index=False))

# Calculate accuracies
nb_acc = accuracy_score(y_test, nb_pred)
rf_acc = accuracy_score(y_test, rf_pred)
nb_auc = roc_auc_score((y_test == 'PD').astype(int), nb_proba[:, 1])
rf_auc = roc_auc_score((y_test == 'PD').astype(int), rf_proba[:, 1])

print(f"\n{'='*80}")
print("VERIFIED RESULTS")
print('='*80)
print(f"\nNaive Bayes (150 features):")
print(f"  Correct: {(nb_pred == y_test).sum()}/14 samples")
print(f"  Accuracy: {nb_acc:.3f} = {nb_acc:.1%}")
print(f"  AUC: {nb_auc:.3f}")

print(f"\nRandom Forest (429 features):")
print(f"  Correct: {(rf_pred == y_test).sum()}/14 samples")
print(f"  Accuracy: {rf_acc:.3f} = {rf_acc:.1%}")
print(f"  AUC: {rf_auc:.3f}")

# ============================================================
# EXPORT 5: METADATA SUMMARY
# ============================================================

metadata = {
    'Data_Source': 'cleanData.csv',
    'Total_Samples': len(data),
    'PD_Samples': (data['PPMI_COHORT'] == 1).sum(),
    'Control_Samples': (data['PPMI_COHORT'] == 0).sum(),
    'Total_Features_Available': len(X.columns),
    'Train_Samples': len(X_train),
    'Test_Samples': len(X_test),
    'Random_Seed': 42,
    'Test_Size_Percent': 20,
    'Train_Test_Stratified': 'Yes',
    'NB_Features_Used': 150,
    'NB_Feature_Selection': 'SelectKBest (f_classif)',
    'RF_Features_Used': 429,
    'RF_Feature_Selection': 'None (all features)',
    'NB_Accuracy': nb_acc,
    'NB_AUC': nb_auc,
    'NB_Correct_Predictions': (nb_pred == y_test).sum(),
    'RF_Accuracy': rf_acc,
    'RF_AUC': rf_auc,
    'RF_Correct_Predictions': (rf_pred == y_test).sum(),
    'RF_n_estimators': 100,
    'RF_min_samples_split': 4,
    'RF_min_samples_leaf': 2
}

metadata_df = pd.DataFrame([metadata]).T
metadata_df.columns = ['Value']
metadata_df.to_csv('EXACT_data_metadata.csv')

print(f"\n✅ Exported: EXACT_data_metadata.csv")

# Export RF feature importances
rf_importances = pd.DataFrame({
    'Feature_ID': X_train.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

rf_importances.to_csv('RF_all_feature_importances.csv', index=False)

print(f"✅ Exported: RF_all_feature_importances.csv")

print("\n" + "="*80)
print("✅ ALL EXPORTS COMPLETE!")
print("="*80)

print("\nGenerated 10 files with complete data:")
print("\n📊 Data Splits:")
print("  1. EXACT_train_set.csv - Training data (56 samples × 429 features)")
print("  2. EXACT_test_set.csv - Test data (14 samples × 429 features)")
print("\n📊 Naive Bayes Specific:")
print("  3. NB_selected_150_features.csv - Which 150 features selected")
print("  4. NB_train_set_150_features.csv - NB training (56×150)")
print("  5. NB_test_set_150_features.csv - NB test (14×150)")
print("\n📊 Predictions:")
print("  6. EXACT_predictions_and_probabilities.csv - All predictions")
print("\n📊 Feature Importances:")
print("  7. RF_all_feature_importances.csv - All 429 features ranked")
print("\n📊 Metadata:")
print("  8. EXACT_data_metadata.csv - Complete configuration")

print("\n💡 Use these files to:")
print("  ✅ Verify results")
print("  ✅ Reproduce analysis")
print("  ✅ Understand exactly what was used")
print("  ✅ Share data with collaborators")

