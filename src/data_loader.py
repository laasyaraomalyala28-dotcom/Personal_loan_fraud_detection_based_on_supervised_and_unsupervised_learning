"""
Data Loading and Preprocessing Module

This module handles:
- Loading loan application datasets
- Data cleaning and validation
- Train-test splitting
- Class imbalance handling with SMOTE
- Data preprocessing pipeline
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from src.config import (
    TEST_SIZE, RANDOM_STATE, STRATIFY,
    USE_SMOTE, SMOTE_SAMPLING_STRATEGY, SMOTE_K_NEIGHBORS,
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN
)


class DataLoader:
    """
    Handles data loading and preprocessing for loan fraud detection
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load loan application data from CSV file
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            DataFrame with loan application data
        """
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} loan applications")
        print(f"Fraud rate: {df[TARGET_COLUMN].mean():.2%}")
        return df
    
    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and clean the input data
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        print("Validating data...")
        
        # Check for required columns
        required_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Handle missing values
        initial_size = len(df)
        df = df.dropna()
        if len(df) < initial_size:
            print(f"Removed {initial_size - len(df)} rows with missing values")
        
        # Remove duplicates
        initial_size = len(df)
        df = df.drop_duplicates()
        if len(df) < initial_size:
            print(f"Removed {initial_size - len(df)} duplicate rows")
        
        # Validate numerical ranges
        df = df[df['income'] > 0]
        df = df[df['loan_amount'] > 0]
        df = df[(df['credit_score'] >= 300) & (df['credit_score'] <= 850)]
        df = df[df['age'] >= 18]
        
        # Validate target column
        df = df[df[TARGET_COLUMN].isin([0, 1])]
        
        print(f"Data validation complete. Final dataset: {len(df)} rows")
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features using Label Encoding
        
        Args:
            df: Input DataFrame
            fit: If True, fit the encoders; if False, use existing encoders
            
        Returns:
            DataFrame with encoded categorical features
        """
        df = df.copy()
        
        # No categorical features in new schema
        if len(CATEGORICAL_FEATURES) == 0:
            return df
        
        for col in CATEGORICAL_FEATURES:
            if col not in df.columns:
                continue
                
            if fit:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                if col in self.label_encoders:
                    # Handle unseen categories
                    known_categories = set(self.label_encoders[col].classes_)
                    df[col] = df[col].apply(
                        lambda x: x if x in known_categories else self.label_encoders[col].classes_[0]
                    )
                    df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def scale_numerical_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler
        
        Args:
            X: Input features
            fit: If True, fit the scaler; if False, use existing scaler
            
        Returns:
            Scaled features
        """
        numerical_cols = [col for col in NUMERICAL_FEATURES if col in X.columns]
        
        if fit:
            X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
        else:
            X[numerical_cols] = self.scaler.transform(X[numerical_cols])
        
        return X
    
    def apply_smote(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply SMOTE to handle class imbalance
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Resampled X and y
        """
        if not USE_SMOTE:
            return X, y
        
        print("Applying SMOTE for class balancing...")
        print(f"Before SMOTE - Fraud cases: {y.sum()}, Legitimate cases: {(y == 0).sum()}")
        
        smote = SMOTE(
            sampling_strategy=SMOTE_SAMPLING_STRATEGY,
            k_neighbors=SMOTE_K_NEIGHBORS,
            random_state=RANDOM_STATE
        )
        
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        print(f"After SMOTE - Fraud cases: {y_resampled.sum()}, Legitimate cases: {(y_resampled == 0).sum()}")
        
        return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled)
    
    def prepare_data(
        self, 
        filepath: str,
        apply_smote: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Complete data preparation pipeline
        
        Args:
            filepath: Path to data file
            apply_smote: Whether to apply SMOTE
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        # Load and validate
        df = self.load_data(filepath)
        df = self.validate_data(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df, fit=True)
        
        # Split features and target
        feature_cols = [col for col in df.columns if col != TARGET_COLUMN]
        X = df[feature_cols]
        y = df[TARGET_COLUMN]
        
        self.feature_names = X.columns.tolist()
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y if STRATIFY else None
        )
        
        print(f"\nTrain set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Scale features
        X_train = self.scale_numerical_features(X_train, fit=True)
        X_test = self.scale_numerical_features(X_test, fit=False)
        
        # Apply SMOTE only on training data
        if apply_smote:
            X_train, y_train = self.apply_smote(X_train, y_train)
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_single_application(self, application: dict) -> pd.DataFrame:
        """
        Preprocess a single loan application for prediction
        
        Args:
            application: Dictionary with application features
            
        Returns:
            Preprocessed feature vector as DataFrame
        """
        # Create DataFrame from single application
        df = pd.DataFrame([application])
        
        # Encode categorical features
        df = self.encode_categorical_features(df, fit=False)
        
        # Ensure all required features are present
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        
        # Select only the features used during training
        df = df[self.feature_names]
        
        # Scale numerical features
        df = self.scale_numerical_features(df, fit=False)
        
        return df


def load_and_preprocess_data(
    filepath: str,
    apply_smote: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Convenience function to load and preprocess data
    
    Args:
        filepath: Path to data file
        apply_smote: Whether to apply SMOTE
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    loader = DataLoader()
    return loader.prepare_data(filepath, apply_smote)


if __name__ == "__main__":
    # Test data loading
    from src.config import SAMPLE_DATA_PATH
    
    if SAMPLE_DATA_PATH.exists():
        X_train, X_test, y_train, y_test = load_and_preprocess_data(str(SAMPLE_DATA_PATH))
        print("\nData loading test successful!")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
    else:
        print(f"Sample data not found at {SAMPLE_DATA_PATH}")
        print("Please generate sample data first.")
