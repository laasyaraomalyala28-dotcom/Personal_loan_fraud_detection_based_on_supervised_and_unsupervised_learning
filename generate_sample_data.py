"""
Generate Sample Loan Application Dataset

Creates a realistic synthetic dataset for personal loan fraud detection.
Includes both legitimate and fraudulent applications with realistic patterns.
"""

import pandas as pd
import numpy as np
from pathlib import Path

from src.config import DATA_DIR

# Set random seed for reproducibility
np.random.seed(42)

def generate_sample_data(n_samples: int = 10000, fraud_rate: float = 0.15) -> pd.DataFrame:
    """
    Generate synthetic loan application data
    
    Args:
        n_samples: Number of samples to generate
        fraud_rate: Proportion of fraudulent applications
        
    Returns:
        DataFrame with loan applications
    """
    print(f"Generating {n_samples} loan applications...")
    
    n_fraud = int(n_samples * fraud_rate)
    n_legitimate = n_samples - n_fraud
    
    # Generate legitimate applications
    legitimate = generate_legitimate_applications(n_legitimate)
    legitimate['fraud_label'] = 0
    
    # Generate fraudulent applications
    fraudulent = generate_fraudulent_applications(n_fraud)
    fraudulent['fraud_label'] = 1
    
    # Combine and shuffle
    df = pd.concat([legitimate, fraudulent], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Generated {len(df)} applications:")
    print(f"  - Legitimate: {(df['fraud_label'] == 0).sum()} ({(df['fraud_label'] == 0).mean():.1%})")
    print(f"  - Fraudulent: {(df['fraud_label'] == 1).sum()} ({(df['fraud_label'] == 1).mean():.1%})")
    
    return df


def generate_legitimate_applications(n: int) -> pd.DataFrame:
    """Generate legitimate loan applications with realistic patterns"""
    
    # Age (adults, normal distribution around 40)
    age = np.random.normal(40, 12, size=n).clip(18, 75).astype(int)
    
    # Income (normal distribution around $60K)
    income = np.random.lognormal(mean=10.9, sigma=0.5, size=n).clip(20000, 200000)
    
    # Loan amount (reasonable relative to income)
    loan_amount = income * np.random.uniform(2, 4, size=n)
    loan_amount = loan_amount.clip(10000, 500000)
    
    # Credit score (normal distribution around 680)
    credit_score = np.random.normal(680, 60, size=n).clip(500, 850).astype(int)
    
    # Employment years (reasonable values)
    employment_years = np.random.gamma(3, 2, size=n).clip(0, 30).astype(int)
    
    # Monthly income variance (reasonable variance)
    monthly_income_variance = np.random.uniform(1000, 10000, size=n)
    
    # Existing debt (reasonable DTI)
    existing_debt = (income * np.random.uniform(0.1, 0.4, size=n)).clip(0, income * 0.7)
    
    # Existing loans (typically 0-4)
    existing_loans = np.random.choice([0, 1, 2, 3, 4], size=n, p=[0.3, 0.3, 0.2, 0.1, 0.1])
    
    # Credit enquiries (few for legitimate users)
    credit_enquiries = np.random.choice([0, 1, 2, 3], size=n, p=[0.4, 0.35, 0.2, 0.05])
    
    return pd.DataFrame({
        'age': age,
        'existing_debt': existing_debt,
        'income': income,
        'loan_amount': loan_amount,
        'credit_score': credit_score,
        'employment_years': employment_years,
        'monthly_income_variance': monthly_income_variance,
        'existing_loans': existing_loans,
        'credit_enquiries': credit_enquiries
    })


def generate_fraudulent_applications(n: int) -> pd.DataFrame:
    """Generate fraudulent loan applications with suspicious patterns"""
    
    # Age (often younger fraudsters)
    age = np.random.gamma(3, 8, size=n).clip(18, 70).astype(int)
    
    # Income (inflated, inconsistent)
    income = np.random.lognormal(mean=11.2, sigma=0.6, size=n).clip(30000, 300000)
    
    # Loan amount (very high relative to income - key fraud indicator)
    loan_amount = income * np.random.uniform(5, 12, size=n)
    loan_amount = loan_amount.clip(50000, 1000000)
    
    # Credit score (fabricated, often in suspicious ranges)
    credit_score_high = np.random.normal(750, 30, size=n//2).clip(700, 850).astype(int)
    credit_score_low = np.random.normal(580, 40, size=n - n//2).clip(300, 650).astype(int)
    credit_score = np.concatenate([credit_score_high, credit_score_low])
    np.random.shuffle(credit_score)
    
    # Employment years (fabricated, often suspiciously low or high)
    employment_years = np.random.choice(range(0, 20), size=n)
    
    # Monthly income variance (high variance for fraud)
    monthly_income_variance = np.random.uniform(5000, 30000, size=n)
    
    # Existing debt (often low to appear creditworthy, or very high)
    existing_debt = (income * np.random.uniform(0.2, 0.8, size=n)).clip(0, income * 0.9)
    
    # Existing loans (fraudsters often have many or none)
    existing_loans = np.random.choice([0, 1, 5, 6, 7], size=n, p=[0.2, 0.2, 0.2, 0.2, 0.2])
    
    # Credit enquiries (many for fraud - desperate for credit)
    credit_enquiries = np.random.choice([5, 6, 7, 8, 9, 10], size=n, p=[0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
    
    return pd.DataFrame({
        'age': age,
        'existing_debt': existing_debt,
        'income': income,
        'loan_amount': loan_amount,
        'credit_score': credit_score,
        'employment_years': employment_years,
        'monthly_income_variance': monthly_income_variance,
        'existing_loans': existing_loans,
        'credit_enquiries': credit_enquiries
    })


if __name__ == "__main__":
    # Generate sample data
    df = generate_sample_data(n_samples=10000, fraud_rate=0.15)
    
    # Save to CSV
    output_path = DATA_DIR / "sample_loan_data.csv"
    df.to_csv(output_path, index=False)
    print(f"\n✓ Sample data saved to {output_path}")
    
    # Display statistics
    print("\nDataset Statistics:")
    print(f"Total samples: {len(df)}")
    print(f"\nFeature Statistics:")
    print(df.describe())
    
    # Check fraud indicators
    print("\nKey Fraud Indicators:")
    df['income_to_loan_ratio'] = df['income'] / df['loan_amount']
    df['debt_service_burden'] = df['existing_debt'] / df['income']
    df['combined_liabilities_ratio'] = (df['existing_debt'] + df['loan_amount']) / df['income']
    
    print("\nIncome-to-Loan Ratio by Fraud Label:")
    print(df.groupby('fraud_label')['income_to_loan_ratio'].describe())
    
    print("\nDebt Service Burden by Fraud Label:")
    print(df.groupby('fraud_label')['debt_service_burden'].describe())
    
    print("\nCombined Liabilities by Fraud Label:")
    print(df.groupby('fraud_label')['combined_liabilities_ratio'].describe())
