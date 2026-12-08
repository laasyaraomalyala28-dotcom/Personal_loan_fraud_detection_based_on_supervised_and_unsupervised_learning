# Personal Loan Fraud Detection Based on Hybrid Supervised and Unsupervised Learning

## Project Overview

This project implements an intelligent and transparent system for detecting personal loan fraud using a hybrid machine learning approach that combines supervised and unsupervised learning techniques. The system is developed as part of a B.Tech final year project for CMR College of Engineering & Technology.

### Problem Statement

Financial institutions lose significant amounts of money due to fraudulent loan applications. Traditional manual and rule-based systems are slow, inefficient, and fail to identify evolving fraud patterns. This project addresses these challenges by developing an automated, intelligent system that:

- Detects both known and novel fraud patterns accurately
- Provides clear explanations for flagged loans (regulatory compliance)
- Reduces manual review work and accelerates loan approvals
- Minimizes financial losses from fraudulent applications

### Research Objectives

1. **Hybrid ML Model**: Integrate supervised algorithms (Logistic Regression, Decision Tree, Random Forest) with unsupervised algorithms (Isolation Forest)
2. **Feature Engineering**: Design domain-driven features (income-to-loan ratio, debt-to-income ratio, composite risk score)
3. **Explainability**: Provide fraud explanations using SHAP (SHapley Additive exPlanations) values
4. **Real-time System**: Create a web-based system for live fraud detection

### Project Scope

- Build advanced hybrid ML model targeting personal loan fraud
- Engineer domain-specific financial features for accurate fraud identification
- Integrate SHAP for visual explanations meeting regulatory transparency needs
- Create interactive Python-based UI for risk predictions with visual explanations
- Evaluate performance using accuracy, recall, precision, F1-score, and ROC-AUC metrics

### Project Limitations

- **Production Integration**: Designed for academic/proof-of-concept; full banking integration out of scope
- **Data Constraints**: Results depend on data quality, recency, and completeness
- **Model Drift**: Fraud techniques evolve; model requires periodic retraining
- **Computational Complexity**: Ensemble methods and SHAP can be resource-intensive
- **Explainability Boundaries**: SHAP shows feature importance but cannot guarantee causal correctness
- **False Positives/Negatives**: Some legitimate applications may be flagged; some fraud may evade detection
- **Limited Scope**: Focused on personal loans only (not credit cards, mortgages, etc.)
- **Regulatory Certification**: Formal regulatory approval beyond current scope

## Architecture

### System Components

```
Input → Preprocessing → Feature Engineering → Hybrid Ensemble → SHAP Explanation → Output
         ↓                    ↓                      ↓                  ↓
    Data Cleaning      Domain Features      Supervised Models    Feature Attribution
                                            Unsupervised Models
```

### Models Used

**Supervised Models:**
- Logistic Regression
- Decision Tree
- Random Forest

**Unsupervised Models:**
- Isolation Forest

**Ensemble Strategy:**
- Weighted averaging of supervised and unsupervised predictions
- Improved over simple 0.5 averaging (Wen & Huang 2022)

### Technology Stack

- **Language**: Python 3.10+
- **Core Libraries**: pandas, numpy, scikit-learn, imbalanced-learn, xgboost
- **Explainability**: SHAP
- **Visualization**: matplotlib, seaborn, plotly
- **UI Framework**: Streamlit
- **Development**: jupyter notebook (for EDA)

## Project Structure

```
loan_fraud_detection/
│
├── README.md                    # This file
├── requirements.txt             # Python dependencies
│
├── data/                        # Data directory
│   ├── raw/                     # Original datasets
│   ├── processed/               # Preprocessed data
│   └── sample_loan_data.csv     # Sample dataset
│
├── src/                         # Source code
│   ├── __init__.py
│   ├── config.py               # Configuration settings
│   ├── data_loader.py          # Data loading and preprocessing
│   ├── feature_engineering.py  # Domain feature creation
│   ├── models.py               # Individual model definitions
│   ├── ensemble.py             # Hybrid ensemble implementation
│   ├── evaluation.py           # Metrics and evaluation plots
│   └── explainability.py       # SHAP integration
│
├── app/                         # Streamlit application
│   └── streamlit_app.py        # Main UI with multiple pages
│
├── notebooks/                   # Jupyter notebooks
│   ├── 01_EDA.ipynb            # Exploratory Data Analysis
│   └── 02_Model_Experiments.ipynb  # Model experimentation
│
└── models/                      # Saved model files
    └── trained_models/
```

## Installation and Setup

### Prerequisites

- Python 3.10 or higher
- pip package manager
- Virtual environment (recommended)

### Step 1: Clone/Download the Project

```bash
# If using git
git clone <repository-url>
cd loan_fraud_detection

# Or extract the project archive
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import streamlit; import sklearn; import shap; print('All dependencies installed successfully!')"
```

## Usage

### Running the Streamlit Application

```bash
# Make sure virtual environment is activated
python -m streamlit run app/streamlit_app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Application Pages

1. **Overview Page**
   - Project description, objectives, and architecture
   - Based on Chapter 1 of project document

2. **Model Training & Evaluation Page**
   - Train/retrain models with button click
   - View performance metrics (accuracy, precision, recall, F1, ROC-AUC)
   - Visualize confusion matrix and ROC curves
   - Compare model performances

3. **Fraud Prediction Page**
   - Input loan application details via form
   - Receive fraud probability and classification
   - View SHAP-based feature importance explanations
   - Understand which features contributed to the prediction

4. **Explainability & Limitations Page**
   - Detailed explanation of model limitations
   - Transparency about system capabilities and constraints
   - Based on "Project Limitations" section

### Using Python Scripts Directly

```python
# Example: Training models programmatically
from src.data_loader import load_and_preprocess_data
from src.feature_engineering import create_features
from src.ensemble import HybridEnsemble

# Load data
X_train, X_test, y_train, y_test = load_and_preprocess_data('data/sample_loan_data.csv')

# Create features
X_train_fe = create_features(X_train)
X_test_fe = create_features(X_test)

# Train ensemble
ensemble = HybridEnsemble()
ensemble.fit(X_train_fe, y_train)

# Predict
predictions = ensemble.predict(X_test_fe)
```

## Dataset Schema

The system expects a CSV file with the following columns:

### Required Features

| Feature | Type | Description |
|---------|------|-------------|
| income | float | Annual income in dollars |
| loan_amount | float | Requested loan amount |
| loan_term | int | Loan duration in months |
| credit_score | int | Credit score (300-850) |
| employment_status | categorical | Employed/Self-Employed/Unemployed |
| years_employed | int | Years in current employment |
| existing_debt | float | Current total debt |
| age | int | Applicant age |
| number_of_dependents | int | Number of dependents |
| home_ownership | categorical | Rent/Own/Mortgage |
| loan_purpose | categorical | Debt consolidation/Home improvement/etc. |
| fraud_label | int | 0 = Legitimate, 1 = Fraud (target variable) |

### Engineered Features (Auto-computed)

- `income_to_loan_ratio`: income / loan_amount
- `debt_to_income_ratio`: existing_debt / income
- `credit_utilization`: existing_debt / (income * 0.43)
- `composite_risk_score`: Weighted combination of risk factors

## Performance Metrics

The system evaluates models using:

- **Accuracy**: Overall correctness
- **Precision**: Positive predictive value (fraud flagging accuracy)
- **Recall**: Sensitivity (fraud detection rate)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve (discrimination ability)
- **Confusion Matrix**: True/false positives and negatives

## Literature Survey Alignment

### Method 1: Wen & Huang (2022)
- **Implementation**: Decision Tree + Isolation Forest with simple averaging
- **Our Improvement**: Weighted ensemble, better feature engineering, SHAP explainability

### Method 2: Engineering Letters (2023)
- **Implementation**: Supervised-only models (LR, DT)
- **Our Improvement**: Hybrid approach catches novel fraud patterns

### Method 3: Hybrid ML with SMOTE (IJREAM 2021)
- **Implementation**: Random Forest + Isolation Forest with SMOTE balancing
- **Our Improvement**: Additional models, better ensemble strategy, production-ready UI

## Academic Mapping

| Document Section | Implementation |
|-----------------|----------------|
| Chapter 1: Problem Statement | README Overview, Streamlit Overview Page |
| Chapter 1: Objectives | src/ensemble.py, src/explainability.py |
| Chapter 1: Scope & Limitations | README, Streamlit Limitations Page |
| Chapter 2: Literature Survey | src/models.py (comparison implementations) |
| Chapter 2: Wen & Huang Method | src/ensemble.py (hybrid strategy) |
| Chapter 2: Supervised Models | src/models.py (LR, DT, RF) |
| Chapter 2: SMOTE Handling | src/data_loader.py (class balancing) |
| Chapter 3: Results | Streamlit Evaluation Page, notebooks/02_Model_Experiments.ipynb |
| Chapter 4: Conclusion | README Conclusion section |

## Key Features

✅ **Hybrid ML Approach**: Combines supervised and unsupervised learning
✅ **Domain Feature Engineering**: Financial ratio features for better detection
✅ **SHAP Explainability**: Transparent, interpretable predictions
✅ **Class Imbalance Handling**: SMOTE and class weights
✅ **Interactive UI**: Streamlit-based web interface
✅ **Real-time Predictions**: Fast scoring for live applications
✅ **Comprehensive Evaluation**: Multiple metrics and visualizations
✅ **Academic-Ready**: Aligned with project document structure

## Development Workflow

1. **Data Preparation**: Load and clean loan application data
2. **Feature Engineering**: Create domain-specific features
3. **Model Training**: Train supervised and unsupervised models
4. **Ensemble Creation**: Combine models with weighted strategy
5. **Evaluation**: Assess performance on test set
6. **Explainability**: Generate SHAP values for transparency
7. **Deployment**: Serve via Streamlit UI

## Troubleshooting

### Common Issues

**Issue**: ImportError for packages
```bash
# Solution: Reinstall requirements
pip install -r requirements.txt --force-reinstall
```

**Issue**: SHAP kernel explainer slow
```bash
# Solution: Use fewer background samples in config.py
SHAP_BACKGROUND_SAMPLES = 50  # Reduce from 100
```

**Issue**: Memory errors during training
```bash
# Solution: Reduce dataset size or use smaller models
MAX_SAMPLES = 10000  # Add to config.py
```

## Contributors

- **MALYALA LAASYA** (22H51A6696)
- **BITUKU VAMSHI** (22H51A66D6)

**Supervisor**: A. Shekar Reddy (Assistant Professor)

**Institution**: CMR College of Engineering & Technology, Hyderabad

## References

1. Wen & Huang (2022): Hybrid Supervised and Unsupervised Learning for Loan Fraud
2. Engineering Letters (2023): Supervised Models for Loan Fraud Using Big Data
3. IJREAM (2021): Hybrid ML for Credit Risk/Fraud with Imbalanced Data

## License

This project is developed for academic purposes as part of B.Tech Computer Science and Engineering (AI&ML) curriculum.

## Contact

For questions or issues, please contact the project team through the department.

---

**Last Updated**: January 2026
**Version**: 1.0.0
