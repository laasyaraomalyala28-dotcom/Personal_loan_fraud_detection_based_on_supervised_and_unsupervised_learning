"""
Configuration settings for Personal Loan Fraud Detection System

This module contains all configuration parameters for the project including:
- File paths
- Model hyperparameters
- Feature engineering settings
- Evaluation metrics configuration
- UI settings
"""

import os
from pathlib import Path

# =============================================================================
# PROJECT PATHS
# =============================================================================

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model directory
MODEL_DIR = BASE_DIR / "models" / "trained_models"

# Ensure directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# Dataset settings
SAMPLE_DATA_PATH = DATA_DIR / "sample_loan_data.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42
STRATIFY = True

# Class imbalance handling
USE_SMOTE = True
SMOTE_SAMPLING_STRATEGY = 0.5  # Minority class will be 50% of majority class
SMOTE_K_NEIGHBORS = 5

# Feature columns (9 raw inputs)
NUMERICAL_FEATURES = [
    'age',
    'existing_debt',
    'income',
    'loan_amount',
    'credit_score',
    'employment_years',
    'monthly_income_variance',
    'existing_loans',
    'credit_enquiries'
]

CATEGORICAL_FEATURES = []

TARGET_COLUMN = 'fraud_label'

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

# Domain-driven feature settings
FEATURE_ENGINEERING_CONFIG = {
    'income_to_loan_ratio': True,
    'debt_service_burden': True,
    'combined_liabilities_ratio': True
}

# Composite risk score weights (based on domain knowledge)
RISK_SCORE_WEIGHTS = {
    'credit_score_factor': 0.3,
    'debt_to_income_factor': 0.25,
    'income_to_loan_factor': 0.25,
    'employment_factor': 0.2
}

# Risk thresholds
CREDIT_SCORE_THRESHOLD_LOW = 600
CREDIT_SCORE_THRESHOLD_HIGH = 700
DTI_THRESHOLD_RISKY = 0.5
INCOME_TO_LOAN_THRESHOLD_LOW = 0.3

# =============================================================================
# MODEL HYPERPARAMETERS
# =============================================================================

# Logistic Regression
LOGISTIC_REGRESSION_CONFIG = {
    'penalty': 'l2',
    'C': 1.0,
    'solver': 'lbfgs',
    'max_iter': 1000,
    'random_state': RANDOM_STATE,
    'class_weight': 'balanced'
}

# Decision Tree
DECISION_TREE_CONFIG = {
    'criterion': 'gini',
    'max_depth': 10,
    'min_samples_split': 20,
    'min_samples_leaf': 10,
    'random_state': RANDOM_STATE,
    'class_weight': 'balanced'
}

# Random Forest
RANDOM_FOREST_CONFIG = {
    'n_estimators': 100,
    'criterion': 'gini',
    'max_depth': 15,
    'min_samples_split': 20,
    'min_samples_leaf': 10,
    'random_state': RANDOM_STATE,
    'class_weight': 'balanced',
    'n_jobs': -1
}

# Isolation Forest
ISOLATION_FOREST_CONFIG = {
    'n_estimators': 100,
    'contamination': 0.1,  # Expected proportion of fraud (adjust based on data)
    'max_samples': 'auto',
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

# =============================================================================
# ENSEMBLE CONFIGURATION
# =============================================================================

# Hybrid ensemble weights
# Improvement over Wen & Huang (2022) simple averaging
ENSEMBLE_WEIGHTS = {
    'logistic_regression': 0.25,
    'decision_tree': 0.20,
    'random_forest': 0.30,
    'isolation_forest': 0.25
}

# Fraud decision threshold
FRAUD_THRESHOLD = 0.5  # Probability above this is classified as fraud

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================

# Metrics to compute
EVALUATION_METRICS = [
    'accuracy',
    'precision',
    'recall',
    'f1_score',
    'roc_auc'
]

# Cross-validation settings
CV_FOLDS = 5

# Plotting settings
FIGURE_SIZE = (10, 6)
DPI = 100

# =============================================================================
# SHAP EXPLAINABILITY CONFIGURATION
# =============================================================================

# SHAP settings
SHAP_BACKGROUND_SAMPLES = 100  # Number of background samples for SHAP
SHAP_MAX_DISPLAY = 10  # Top features to display in plots

# Explainability output
SHAP_PLOTS_DIR = BASE_DIR / "outputs" / "shap_plots"
SHAP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# STREAMLIT UI CONFIGURATION
# =============================================================================

# UI Settings
PAGE_TITLE = "Personal Loan Fraud Detection System"
PAGE_ICON = "🏦"
LAYOUT = "wide"

# Sidebar configuration
SIDEBAR_STATE = "expanded"

# Form input defaults (9 inputs)
DEFAULT_AGE = 35
DEFAULT_EXISTING_DEBT = 50000
DEFAULT_INCOME = 75000
DEFAULT_LOAN_AMOUNT = 200000
DEFAULT_CREDIT_SCORE = 650
DEFAULT_EMPLOYMENT_YEARS = 5
DEFAULT_MONTHLY_INCOME_VARIANCE = 5000
DEFAULT_EXISTING_LOANS = 2
DEFAULT_CREDIT_ENQUIRIES = 2

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

# Logging level
LOG_LEVEL = "INFO"

# Log file
LOG_FILE = BASE_DIR / "logs" / "fraud_detection.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PRODUCTION SETTINGS (LIMITATIONS)
# =============================================================================

# Performance constraints
MAX_PREDICTION_TIME_SECONDS = 5  # Target response time
MAX_BATCH_SIZE = 1000  # Maximum applications to process at once

# Model refresh settings
MODEL_DRIFT_CHECK_INTERVAL_DAYS = 30
MODEL_RETRAIN_THRESHOLD_ACCURACY = 0.85

# =============================================================================
# PROJECT METADATA
# =============================================================================

PROJECT_INFO = {
    'title': 'Personal Loan Fraud Detection Based on Hybrid Supervised and Unsupervised Learning',
    'authors': ['MALYALA LAASYA (22H51A6696)', 'BITUKU VAMSHI (22H51A66D6)'],
    'supervisor': 'A. Shekar Reddy (Assistant Professor)',
    'institution': 'CMR College of Engineering & Technology',
    'department': 'Computer Science and Engineering (AI&ML)',
    'year': '2025-2026',
    'version': '1.0.0'
}

# Literature survey methods
LITERATURE_METHODS = {
    'wen_huang_2022': {
        'name': 'Wen & Huang (2022): Hybrid Supervised and Unsupervised',
        'models': ['Decision Tree', 'Isolation Forest'],
        'ensemble': 'Simple Averaging (0.5)'
    },
    'engineering_letters_2023': {
        'name': 'Engineering Letters (2023): Supervised Models',
        'models': ['Logistic Regression', 'Decision Tree'],
        'ensemble': 'None (Single Model)'
    },
    'ijream_2021': {
        'name': 'IJREAM (2021): Hybrid ML with SMOTE',
        'models': ['Random Forest', 'Isolation Forest'],
        'ensemble': 'Averaging with SMOTE'
    }
}
