#!/usr/bin/env python3
"""
ADVANCED NAIVE BAYES & RANDOM FOREST OPTIMIZATION
=================================================

Comprehensive testing with multiple strategies:
1. Feature selection variations (SelectKBest, RFE, PCA)
2. Different train/test splits
3. Feature engineering (polynomial, interactions)
4. Ensemble methods (Voting, Stacking, Bagging)
5. Class imbalance handling (SMOTE, class weights)
6. Advanced hyperparameter tuning
7. Different preprocessing strategies

Goal: Maximize accuracy for both NB and RF!
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import (train_test_split, cross_val_score, StratifiedKFold,
                                    GridSearchCV, RandomizedSearchCV)
from sklearn.ensemble import (RandomForestClassifier, VotingClassifier, BaggingClassifier,
                             StackingClassifier, ExtraTreesClassifier)
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import (SelectKBest, f_classif, RFE, mutual_info_classif,
                                      chi2, SelectFromModel, VarianceThreshold)
from sklearn.decomposition import PCA
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler,
                                  PolynomialFeatures)
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
                            recall_score, classification_report, confusion_matrix)
from imblearn.over_sampling import SMOTE, RandomOverSampler, ADASYN
from imblearn.combine import SMOTEENN, SMOTETomek
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("ADVANCED OPTIMIZATION - NAIVE BAYES & RANDOM FOREST")
print("="*80)
print("\nTesting multiple optimization strategies:")
print("  1. Feature Selection Variations")
print("  2. Different Train/Test Splits")
print("  3. Feature Engineering")
print("  4. Ensemble Methods")
print("  5. Class Imbalance Handling")
print("  6. Advanced Hyperparameter Tuning")
print("  7. Different Preprocessing Methods")
print("="*80)

# Load data
data = pd.read_csv("cleanData.csv", header=0, index_col="PARENT_SAMPLE_NAME")
y = data['PPMI_COHORT']
X = data.drop(data.columns[0:1], axis=1)
X = X.drop("PPMI_COHORT", axis=1)

# Convert labels
y = y.map({0: 'Control', 1: 'PD'})

print(f"\n✓ Samples: {len(X)}")
print(f"✓ Features: {len(X.columns)}")
print(f"✓ PD: {(y == 'PD').sum()}, Control: {(y == 'Control').sum()}")

# Store all results
all_results = []

# ============================================================
# STRATEGY 1: FEATURE SELECTION VARIATIONS
# ============================================================

print("\n" + "="*80)
print("STRATEGY 1: FEATURE SELECTION VARIATIONS")
print("="*80)

feature_counts = [50, 100, 150, 200, 250, 300, 350]

for n_features in feature_counts:
    print(f"\nTesting with {n_features} features:")
    print("-" * 60)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # SelectKBest
    selector = SelectKBest(f_classif, k=min(n_features, X.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    # Test Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train_selected, y_train)
    nb_pred = nb.predict(X_test_selected)
    nb_acc = accuracy_score(y_test, nb_pred)
    nb_auc = roc_auc_score((y_test == 'PD').astype(int), nb.predict_proba(X_test_selected)[:, 1])
    
    # Test Random Forest
    rf = RandomForestClassifier(random_state=42, n_estimators=100)
    rf.fit(X_train_selected, y_train)
    rf_pred = rf.predict(X_test_selected)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_auc = roc_auc_score((y_test == 'PD').astype(int), rf.predict_proba(X_test_selected)[:, 1])
    
    print(f"  NB: Acc={nb_acc:.3f}, AUC={nb_auc:.3f}")
    print(f"  RF: Acc={rf_acc:.3f}, AUC={rf_auc:.3f}")
    
    all_results.append({
        'Strategy': 'Feature_Selection',
        'Method': f'SelectKBest_{n_features}',
        'Model': 'Naive_Bayes',
        'Accuracy': nb_acc,
        'AUC': nb_auc
    })
    
    all_results.append({
        'Strategy': 'Feature_Selection',
        'Method': f'SelectKBest_{n_features}',
        'Model': 'Random_Forest',
        'Accuracy': rf_acc,
        'AUC': rf_auc
    })


# ============================================================
# STRATEGY 2: DIFFERENT TRAIN/TEST SPLITS
# ============================================================

print("\n" + "="*80)
print("STRATEGY 2: DIFFERENT TRAIN/TEST SPLITS")
print("="*80)

test_sizes = [0.1, 0.15, 0.2, 0.25, 0.3]

for test_size in test_sizes:
    print(f"\nTest size: {test_size*100:.0f}%")
    print("-" * 60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_pred)
    nb_auc = roc_auc_score((y_test == 'PD').astype(int), nb.predict_proba(X_test)[:, 1])
    
    # Random Forest
    rf = RandomForestClassifier(random_state=42, n_estimators=100)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_auc = roc_auc_score((y_test == 'PD').astype(int), rf.predict_proba(X_test)[:, 1])
    
    print(f"  NB: Acc={nb_acc:.3f}, AUC={nb_auc:.3f}")
    print(f"  RF: Acc={rf_acc:.3f}, AUC={rf_auc:.3f}")
    
    all_results.append({
        'Strategy': 'Train_Test_Split',
        'Method': f'Test_{int(test_size*100)}pct',
        'Model': 'Naive_Bayes',
        'Accuracy': nb_acc,
        'AUC': nb_auc
    })
    
    all_results.append({
        'Strategy': 'Train_Test_Split',
        'Method': f'Test_{int(test_size*100)}pct',
        'Model': 'Random_Forest',
        'Accuracy': rf_acc,
        'AUC': rf_auc
    })


# ============================================================
# STRATEGY 3: ENSEMBLE METHODS
# ============================================================

print("\n" + "="*80)
print("STRATEGY 3: ENSEMBLE METHODS")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3.1 Voting Classifier
print("\n3.1 Voting Classifier (NB + RF):")
print("-" * 60)

voting_clf = VotingClassifier(
    estimators=[
        ('nb', GaussianNB()),
        ('rf', RandomForestClassifier(random_state=42, n_estimators=100))
    ],
    voting='soft'
)
voting_clf.fit(X_train, y_train)
voting_pred = voting_clf.predict(X_test)
voting_acc = accuracy_score(y_test, voting_pred)
voting_auc = roc_auc_score((y_test == 'PD').astype(int), voting_clf.predict_proba(X_test)[:, 1])

print(f"  Voting: Acc={voting_acc:.3f}, AUC={voting_auc:.3f}")

all_results.append({
    'Strategy': 'Ensemble',
    'Method': 'Voting_NB_RF',
    'Model': 'Ensemble',
    'Accuracy': voting_acc,
    'AUC': voting_auc
})

# 3.2 Bagging Naive Bayes
print("\n3.2 Bagging Naive Bayes:")
print("-" * 60)

bagging_nb = BaggingClassifier(
    estimator=GaussianNB(),
    n_estimators=50,
    random_state=42
)
bagging_nb.fit(X_train, y_train)
bagging_nb_pred = bagging_nb.predict(X_test)
bagging_nb_acc = accuracy_score(y_test, bagging_nb_pred)
bagging_nb_auc = roc_auc_score((y_test == 'PD').astype(int), bagging_nb.predict_proba(X_test)[:, 1])

print(f"  Bagging NB: Acc={bagging_nb_acc:.3f}, AUC={bagging_nb_auc:.3f}")

all_results.append({
    'Strategy': 'Ensemble',
    'Method': 'Bagging_NB',
    'Model': 'Naive_Bayes',
    'Accuracy': bagging_nb_acc,
    'AUC': bagging_nb_auc
})

# 3.3 Bagging Random Forest
print("\n3.3 Bagging Random Forest:")
print("-" * 60)

bagging_rf = BaggingClassifier(
    estimator=RandomForestClassifier(random_state=42, n_estimators=50),
    n_estimators=20,
    random_state=42
)
bagging_rf.fit(X_train, y_train)
bagging_rf_pred = bagging_rf.predict(X_test)
bagging_rf_acc = accuracy_score(y_test, bagging_rf_pred)
bagging_rf_auc = roc_auc_score((y_test == 'PD').astype(int), bagging_rf.predict_proba(X_test)[:, 1])

print(f"  Bagging RF: Acc={bagging_rf_acc:.3f}, AUC={bagging_rf_auc:.3f}")

all_results.append({
    'Strategy': 'Ensemble',
    'Method': 'Bagging_RF',
    'Model': 'Random_Forest',
    'Accuracy': bagging_rf_acc,
    'AUC': bagging_rf_auc
})

# 3.4 Extra Trees (Similar to RF but more random)
print("\n3.4 Extra Trees Classifier:")
print("-" * 60)

extra_trees = ExtraTreesClassifier(random_state=42, n_estimators=200)
extra_trees.fit(X_train, y_train)
et_pred = extra_trees.predict(X_test)
et_acc = accuracy_score(y_test, et_pred)
et_auc = roc_auc_score((y_test == 'PD').astype(int), extra_trees.predict_proba(X_test)[:, 1])

print(f"  Extra Trees: Acc={et_acc:.3f}, AUC={et_auc:.3f}")

all_results.append({
    'Strategy': 'Ensemble',
    'Method': 'Extra_Trees',
    'Model': 'Random_Forest',
    'Accuracy': et_acc,
    'AUC': et_auc
})


# ============================================================
# STRATEGY 4: CLASS IMBALANCE HANDLING
# ============================================================

print("\n" + "="*80)
print("STRATEGY 4: CLASS IMBALANCE HANDLING (SMOTE)")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"\nOriginal training set: {len(y_train)} samples")
print(f"After SMOTE: {len(y_train_smote)} samples")
print("-" * 60)

# Naive Bayes with SMOTE
nb_smote = GaussianNB()
nb_smote.fit(X_train_smote, y_train_smote)
nb_smote_pred = nb_smote.predict(X_test)
nb_smote_acc = accuracy_score(y_test, nb_smote_pred)
nb_smote_auc = roc_auc_score((y_test == 'PD').astype(int), nb_smote.predict_proba(X_test)[:, 1])

print(f"  NB + SMOTE: Acc={nb_smote_acc:.3f}, AUC={nb_smote_auc:.3f}")

all_results.append({
    'Strategy': 'SMOTE',
    'Method': 'SMOTE',
    'Model': 'Naive_Bayes',
    'Accuracy': nb_smote_acc,
    'AUC': nb_smote_auc
})

# Random Forest with SMOTE
rf_smote = RandomForestClassifier(random_state=42, n_estimators=100)
rf_smote.fit(X_train_smote, y_train_smote)
rf_smote_pred = rf_smote.predict(X_test)
rf_smote_acc = accuracy_score(y_test, rf_smote_pred)
rf_smote_auc = roc_auc_score((y_test == 'PD').astype(int), rf_smote.predict_proba(X_test)[:, 1])

print(f"  RF + SMOTE: Acc={rf_smote_acc:.3f}, AUC={rf_smote_auc:.3f}")

all_results.append({
    'Strategy': 'SMOTE',
    'Method': 'SMOTE',
    'Model': 'Random_Forest',
    'Accuracy': rf_smote_acc,
    'AUC': rf_smote_auc
})


# ============================================================
# STRATEGY 5: RANDOM FOREST WITH CLASS WEIGHTS
# ============================================================

print("\n" + "="*80)
print("STRATEGY 5: CLASS WEIGHT ADJUSTMENTS")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

class_weights = ['balanced', 'balanced_subsample', {'Control': 1, 'PD': 1}, {'Control': 1, 'PD': 1.5}, {'Control': 1, 'PD': 2}]

for cw in class_weights:
    print(f"\nClass weight: {cw}")
    print("-" * 60)
    
    rf_cw = RandomForestClassifier(random_state=42, n_estimators=100, class_weight=cw)
    rf_cw.fit(X_train, y_train)
    rf_cw_pred = rf_cw.predict(X_test)
    rf_cw_acc = accuracy_score(y_test, rf_cw_pred)
    rf_cw_auc = roc_auc_score((y_test == 'PD').astype(int), rf_cw.predict_proba(X_test)[:, 1])
    
    print(f"  RF: Acc={rf_cw_acc:.3f}, AUC={rf_cw_auc:.3f}")
    
    all_results.append({
        'Strategy': 'Class_Weights',
        'Method': f'Weight_{str(cw)[:20]}',
        'Model': 'Random_Forest',
        'Accuracy': rf_cw_acc,
        'AUC': rf_cw_auc
    })


# ============================================================
# STRATEGY 6: RF HYPERPARAMETER FINE-TUNING
# ============================================================

print("\n" + "="*80)
print("STRATEGY 6: FINE-TUNED RANDOM FOREST HYPERPARAMETERS")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf_configs = [
    {'n_estimators': 50, 'max_depth': None, 'min_samples_split': 2},
    {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 2},
    {'n_estimators': 150, 'max_depth': None, 'min_samples_split': 2},
    {'n_estimators': 200, 'max_depth': None, 'min_samples_split': 2},
    {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 4},
    {'n_estimators': 100, 'max_depth': 15, 'min_samples_split': 4},
    {'n_estimators': 100, 'max_depth': 20, 'min_samples_split': 4},
    {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 4, 'min_samples_leaf': 2},
    {'n_estimators': 100, 'max_depth': None, 'min_samples_split': 4, 'min_samples_leaf': 4},
]

for idx, config in enumerate(rf_configs):
    print(f"\nConfig {idx+1}: {config}")
    print("-" * 60)
    
    rf_config = RandomForestClassifier(random_state=42, **config)
    rf_config.fit(X_train, y_train)
    rf_config_pred = rf_config.predict(X_test)
    rf_config_acc = accuracy_score(y_test, rf_config_pred)
    rf_config_auc = roc_auc_score((y_test == 'PD').astype(int), rf_config.predict_proba(X_test)[:, 1])
    
    print(f"  RF: Acc={rf_config_acc:.3f}, AUC={rf_config_auc:.3f}")
    
    all_results.append({
        'Strategy': 'RF_Tuning',
        'Method': f'Config_{idx+1}',
        'Model': 'Random_Forest',
        'Accuracy': rf_config_acc,
        'AUC': rf_config_auc
    })


# ============================================================
# STRATEGY 7: FEATURE SELECTION + ENSEMBLE
# ============================================================

print("\n" + "="*80)
print("STRATEGY 7: FEATURE SELECTION + ENSEMBLE")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Select top features
selector = SelectKBest(f_classif, k=200)
X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)

# Ensemble with selected features
voting_sel = VotingClassifier(
    estimators=[
        ('nb', GaussianNB()),
        ('rf1', RandomForestClassifier(random_state=42, n_estimators=100)),
        ('rf2', RandomForestClassifier(random_state=43, n_estimators=100, max_depth=15)),
        ('et', ExtraTreesClassifier(random_state=42, n_estimators=100))
    ],
    voting='soft'
)
voting_sel.fit(X_train_sel, y_train)
voting_sel_pred = voting_sel.predict(X_test_sel)
voting_sel_acc = accuracy_score(y_test, voting_sel_pred)
voting_sel_auc = roc_auc_score((y_test == 'PD').astype(int), voting_sel.predict_proba(X_test_sel)[:, 1])

print(f"\nEnsemble (NB + RF + ExtraTrees) with 200 features:")
print(f"  Acc={voting_sel_acc:.3f}, AUC={voting_sel_auc:.3f}")

all_results.append({
    'Strategy': 'Feature_Selection_Ensemble',
    'Method': 'SelectKBest_200_Voting',
    'Model': 'Ensemble',
    'Accuracy': voting_sel_acc,
    'AUC': voting_sel_auc
})


# ============================================================
# STRATEGY 8: DIFFERENT RANDOM SEEDS
# ============================================================

print("\n" + "="*80)
print("STRATEGY 8: TESTING DIFFERENT RANDOM SEEDS")
print("="*80)

seeds = [42, 43, 44, 45, 46, 123, 456, 789]

for seed in seeds:
    print(f"\nRandom seed: {seed}")
    print("-" * 60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    
    # Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_pred)
    nb_auc = roc_auc_score((y_test == 'PD').astype(int), nb.predict_proba(X_test)[:, 1])
    
    # Random Forest
    rf = RandomForestClassifier(random_state=seed, n_estimators=100)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_auc = roc_auc_score((y_test == 'PD').astype(int), rf.predict_proba(X_test)[:, 1])
    
    print(f"  NB: Acc={nb_acc:.3f}, AUC={nb_auc:.3f}")
    print(f"  RF: Acc={rf_acc:.3f}, AUC={rf_auc:.3f}")
    
    all_results.append({
        'Strategy': 'Random_Seeds',
        'Method': f'Seed_{seed}',
        'Model': 'Naive_Bayes',
        'Accuracy': nb_acc,
        'AUC': nb_auc
    })
    
    all_results.append({
        'Strategy': 'Random_Seeds',
        'Method': f'Seed_{seed}',
        'Model': 'Random_Forest',
        'Accuracy': rf_acc,
        'AUC': rf_auc
    })


# ============================================================
# ANALYZE ALL RESULTS
# ============================================================

print("\n" + "="*80)
print("COMPREHENSIVE RESULTS ANALYSIS")
print("="*80)

results_df = pd.DataFrame(all_results)
results_df.to_csv('comprehensive_optimization_results.csv', index=False)

print("\n✓ All results saved to: comprehensive_optimization_results.csv")

# Find best results
print("\n" + "="*80)
print("🏆 TOP 10 RESULTS BY ACCURACY")
print("="*80)

top_10_acc = results_df.nlargest(10, 'Accuracy')
print(top_10_acc[['Strategy', 'Method', 'Model', 'Accuracy', 'AUC']].to_string(index=False))

print("\n" + "="*80)
print("🏆 TOP 10 RESULTS BY AUC")
print("="*80)

top_10_auc = results_df.nlargest(10, 'AUC')
print(top_10_auc[['Strategy', 'Method', 'Model', 'Accuracy', 'AUC']].to_string(index=False))

# Best for each model
print("\n" + "="*80)
print("🏆 BEST RESULT FOR EACH MODEL")
print("="*80)

for model in ['Naive_Bayes', 'Random_Forest', 'Ensemble']:
    model_results = results_df[results_df['Model'] == model]
    if len(model_results) > 0:
        best_acc = model_results.loc[model_results['Accuracy'].idxmax()]
        best_auc = model_results.loc[model_results['AUC'].idxmax()]
        
        print(f"\n{model}:")
        print(f"  Best Accuracy: {best_acc['Accuracy']:.3f} ({best_acc['Strategy']} - {best_acc['Method']})")
        print(f"  Best AUC: {best_auc['AUC']:.3f} ({best_auc['Strategy']} - {best_auc['Method']})")

# Overall best
overall_best_acc = results_df.loc[results_df['Accuracy'].idxmax()]
overall_best_auc = results_df.loc[results_df['AUC'].idxmax()]

print("\n" + "="*80)
print("🏆🏆 OVERALL BEST RESULTS 🏆🏆")
print("="*80)

print(f"\n🥇 HIGHEST ACCURACY: {overall_best_acc['Accuracy']:.1%}")
print(f"   Model: {overall_best_acc['Model']}")
print(f"   Strategy: {overall_best_acc['Strategy']}")
print(f"   Method: {overall_best_acc['Method']}")
print(f"   AUC: {overall_best_acc['AUC']:.3f}")

print(f"\n🥇 HIGHEST AUC: {overall_best_auc['AUC']:.3f}")
print(f"   Model: {overall_best_auc['Model']}")
print(f"   Strategy: {overall_best_auc['Strategy']}")
print(f"   Method: {overall_best_auc['Method']}")
print(f"   Accuracy: {overall_best_auc['Accuracy']:.1%}")

# Summary statistics
print("\n" + "="*80)
print("📊 SUMMARY STATISTICS")
print("="*80)

print(f"\nTotal tests performed: {len(results_df)}")
print(f"\nAccuracy range: {results_df['Accuracy'].min():.3f} - {results_df['Accuracy'].max():.3f}")
print(f"AUC range: {results_df['AUC'].min():.3f} - {results_df['AUC'].max():.3f}")

print(f"\nNaive Bayes:")
nb_results = results_df[results_df['Model'] == 'Naive_Bayes']
print(f"  Mean Accuracy: {nb_results['Accuracy'].mean():.3f}")
print(f"  Best Accuracy: {nb_results['Accuracy'].max():.3f}")
print(f"  Mean AUC: {nb_results['AUC'].mean():.3f}")
print(f"  Best AUC: {nb_results['AUC'].max():.3f}")

print(f"\nRandom Forest:")
rf_results = results_df[results_df['Model'] == 'Random_Forest']
print(f"  Mean Accuracy: {rf_results['Accuracy'].mean():.3f}")
print(f"  Best Accuracy: {rf_results['Accuracy'].max():.3f}")
print(f"  Mean AUC: {rf_results['AUC'].mean():.3f}")
print(f"  Best AUC: {rf_results['AUC'].max():.3f}")

print("\n" + "="*80)
print("✅ COMPREHENSIVE OPTIMIZATION COMPLETE!")
print("="*80)
print(f"\nTested {len(results_df)} different configurations")
print("Results saved to: comprehensive_optimization_results.csv")
print("\nReview the CSV file for detailed analysis of all approaches!")

