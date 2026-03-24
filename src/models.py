"""
Machine Learning Models Module

Implements individual supervised and unsupervised models for fraud detection:
- Logistic Regression (Supervised)
- Decision Tree (Supervised)
- Random Forest (Supervised)
- Isolation Forest (Unsupervised)

Based on literature survey methods from:
- Wen & Huang (2022)
- Engineering Letters (2023)
- IJREAM (2021)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.base import BaseEstimator, ClassifierMixin
from typing import Optional
import joblib

from src.config import (
    LOGISTIC_REGRESSION_CONFIG,
    DECISION_TREE_CONFIG,
    RANDOM_FOREST_CONFIG,
    ISOLATION_FOREST_CONFIG,
    MODEL_DIR
)


class SupervisedModel:
    """
    Wrapper for supervised classification models
    """
    
    def __init__(self, model_type: str = 'logistic_regression'):
        """
        Initialize supervised model
        
        Args:
            model_type: Type of model ('logistic_regression', 'decision_tree', 'random_forest')
        """
        self.model_type = model_type
        self.model = self._initialize_model()
        self.is_fitted = False
    
    def _initialize_model(self):
        """Initialize the appropriate sklearn model"""
        if self.model_type == 'logistic_regression':
            return LogisticRegression(**LOGISTIC_REGRESSION_CONFIG)
        elif self.model_type == 'decision_tree':
            return DecisionTreeClassifier(**DECISION_TREE_CONFIG)
        elif self.model_type == 'random_forest':
            return RandomForestClassifier(**RANDOM_FOREST_CONFIG)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Train the supervised model
        
        Args:
            X: Training features
            y: Training labels
        """
        print(f"Training {self.model_type}...")
        self.model.fit(X, y)
        self.is_fitted = True
        print(f"{self.model_type} training complete.")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class labels
        
        Args:
            X: Features
            
        Returns:
            Predicted labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities
        
        Args:
            X: Features
            
        Returns:
            Predicted probabilities for each class
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict_proba(X)
    
    def get_fraud_probability(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get probability of fraud (class 1)
        
        Args:
            X: Features
            
        Returns:
            Fraud probabilities
        """
        proba = self.predict_proba(X)
        return proba[:, 1]  # Return probability of fraud class
    
    def save(self, filepath: Optional[str] = None):
        """
        Save model to disk
        
        Args:
            filepath: Path to save model (optional)
        """
        if filepath is None:
            filepath = MODEL_DIR / f"{self.model_type}_model.pkl"
        
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: Optional[str] = None):
        """
        Load model from disk
        
        Args:
            filepath: Path to load model from (optional)
        """
        if filepath is None:
            filepath = MODEL_DIR / f"{self.model_type}_model.pkl"
        
        self.model = joblib.load(filepath)
        self.is_fitted = True
        print(f"Model loaded from {filepath}")


class UnsupervisedAnomalyModel:
    """
    Wrapper for unsupervised anomaly detection models
    Specifically implements Isolation Forest
    """
    
    def __init__(self):
        """Initialize Isolation Forest model"""
        self.model = IsolationForest(**ISOLATION_FOREST_CONFIG)
        self.is_fitted = False
    
    def fit(self, X: pd.DataFrame):
        """
        Train the unsupervised model
        
        Args:
            X: Training features (no labels needed)
        """
        print("Training Isolation Forest (unsupervised)...")
        self.model.fit(X)
        self.is_fitted = True
        print("Isolation Forest training complete.")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict anomaly labels
        
        Args:
            X: Features
            
        Returns:
            Anomaly predictions (-1 for outliers/fraud, 1 for inliers/legitimate)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)
    
    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        """
        Compute anomaly score
        
        Args:
            X: Features
            
        Returns:
            Anomaly scores (more negative = more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.decision_function(X)
    
    def get_anomaly_score(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get normalized anomaly score (0-1 scale where 1 = most anomalous)
        
        Args:
            X: Features
            
        Returns:
            Normalized anomaly scores
        """
        scores = self.decision_function(X)
        
        # Normalize to 0-1 range
        # More negative score = more anomalous = higher fraud probability
        scores_normalized = 1 / (1 + np.exp(scores))  # Sigmoid transformation
        
        return scores_normalized
    
    def save(self, filepath: Optional[str] = None):
        """
        Save model to disk
        
        Args:
            filepath: Path to save model (optional)
        """
        if filepath is None:
            filepath = MODEL_DIR / "isolation_forest_model.pkl"
        
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: Optional[str] = None):
        """
        Load model from disk
        
        Args:
            filepath: Path to load model from (optional)
        """
        if filepath is None:
            filepath = MODEL_DIR / "isolation_forest_model.pkl"
        
        self.model = joblib.load(filepath)
        self.is_fitted = True
        print(f"Model loaded from {filepath}")


class ModelFactory:
    """
    Factory class for creating models
    """
    
    @staticmethod
    def create_model(model_type: str):
        """
        Create a model instance
        
        Args:
            model_type: Type of model to create
            
        Returns:
            Model instance
        """
        if model_type in ['logistic_regression', 'decision_tree', 'random_forest']:
            return SupervisedModel(model_type)
        elif model_type == 'isolation_forest':
            return UnsupervisedAnomalyModel()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    @staticmethod
    def create_all_models():
        """
        Create all models used in the hybrid system
        
        Returns:
            Dictionary of model instances
        """
        return {
            'logistic_regression': SupervisedModel('logistic_regression'),
            'decision_tree': SupervisedModel('decision_tree'),
            'random_forest': SupervisedModel('random_forest'),
            'isolation_forest': UnsupervisedAnomalyModel()
        }


if __name__ == "__main__":
    # Test model creation
    print("Testing Model Creation...")
    
    # Create sample data
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    y = pd.Series(y)
    
    # Test supervised model
    print("\n1. Testing Logistic Regression:")
    lr_model = SupervisedModel('logistic_regression')
    lr_model.fit(X, y)
    fraud_proba = lr_model.get_fraud_probability(X[:5])
    print(f"Fraud probabilities (first 5): {fraud_proba}")
    
    # Test unsupervised model
    print("\n2. Testing Isolation Forest:")
    if_model = UnsupervisedAnomalyModel()
    if_model.fit(X)
    anomaly_scores = if_model.get_anomaly_score(X[:5])
    print(f"Anomaly scores (first 5): {anomaly_scores}")
    
    # Test factory
    print("\n3. Testing Model Factory:")
    all_models = ModelFactory.create_all_models()
    print(f"Created models: {list(all_models.keys())}")
    
    print("\n✓ All model tests passed!")
