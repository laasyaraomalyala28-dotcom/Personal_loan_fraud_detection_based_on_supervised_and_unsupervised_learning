"""
Feature Engineering Module

Implements domain-driven feature engineering for loan fraud detection.

Key Features Created:
- Income-to-Loan Ratio (ILR): Annual_Income / Loan_Amount
- Debt Service Burden (DSB): Existing_Debt / Annual_Income
- Combined Liabilities Ratio (CLR): (Existing_Debt + Requested_Loan) / Income
"""

import pandas as pd
import numpy as np
from typing import Dict

from src.config import FEATURE_ENGINEERING_CONFIG


class FeatureEngineer:
    """
    Creates domain-driven features for fraud detection
    """
    
    def __init__(self):
        self.config = FEATURE_ENGINEERING_CONFIG
    
    def create_income_to_loan_ratio(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create Income-to-Loan Ratio (ILR)
        ILR = Annual_Income / Loan_Amount
        Higher ratio = Lower risk (borrower income covers loan better)
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with new feature
        """
        if not self.config.get('income_to_loan_ratio', True):
            return df
        
        df = df.copy()
        df['income_to_loan_ratio'] = df['income'] / (df['loan_amount'] + 1e-6)
        df['income_to_loan_ratio'] = df['income_to_loan_ratio'].clip(0, 10)
        
        return df
    
    def create_debt_service_burden(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create Debt Service Burden (DSB)
        DSB = Existing_Debt / Annual_Income
        Higher ratio = Higher risk (more existing debt burden)
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with new feature
        """
        if not self.config.get('debt_service_burden', True):
            return df
        
        df = df.copy()
        df['debt_service_burden'] = df['existing_debt'] / (df['income'] + 1e-6)
        df['debt_service_burden'] = df['debt_service_burden'].clip(0, 5)
        
        return df
    
    def create_combined_liabilities_ratio(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create Combined Liabilities Ratio (CLR)
        CLR = (Existing_Debt + Requested_Loan) / Income
        Higher ratio = Higher risk (total debt burden)
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with new feature
        """
        if not self.config.get('combined_liabilities_ratio', True):
            return df
        
        df = df.copy()
        df['combined_liabilities_ratio'] = (df['existing_debt'] + df['loan_amount']) / (df['income'] + 1e-6)
        df['combined_liabilities_ratio'] = df['combined_liabilities_ratio'].clip(0, 10)
        
        return df
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all engineered features
        
        Args:
            df: Input DataFrame with base features
            
        Returns:
            DataFrame with all engineered features
        """
        print("Engineering domain-driven features...")
        
        df = df.copy()
        
        # Create all new features
        df = self.create_income_to_loan_ratio(df)
        df = self.create_debt_service_burden(df)
        df = self.create_combined_liabilities_ratio(df)
        
        print(f"Feature engineering complete. Total features: {len(df.columns)}")
        
        return df
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """
        Get descriptions of all engineered features
        
        Returns:
            Dictionary mapping feature names to descriptions
        """
        return {
            'income_to_loan_ratio': 'Annual Income / Loan Amount (higher = lower risk)',
            'debt_service_burden': 'Existing Debt / Annual Income (higher = higher risk)',
            'combined_liabilities_ratio': '(Existing Debt + Loan) / Income (higher = higher risk)'
        }


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience function to create all engineered features
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with engineered features
    """
    engineer = FeatureEngineer()
    return engineer.create_all_features(df)


if __name__ == "__main__":
    # Test feature engineering
    import pandas as pd
    
    # Sample data
    sample_df = pd.DataFrame({
        'income': [75000, 50000, 100000],
        'loan_amount': [200000, 150000, 250000],
        'existing_debt': [30000, 50000, 40000],
        'credit_score': [700, 620, 750],
        'years_employed': [7, 2, 10],
        'age': [35, 28, 45]
    })
    
    print("Original DataFrame:")
    print(sample_df)
    
    engineer = FeatureEngineer()
    result = engineer.create_all_features(sample_df)
    
    print("\nDataFrame with Engineered Features:")
    print(result)
    
    print("\nFeature Descriptions:")
    for name, desc in engineer.get_feature_descriptions().items():
        print(f"- {name}: {desc}")
