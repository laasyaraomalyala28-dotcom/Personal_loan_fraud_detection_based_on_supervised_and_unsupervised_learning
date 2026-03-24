"""
Hybrid Ensemble Module

Implements the hybrid supervised + unsupervised ensemble approach.
This is an improvement over the simple averaging used in Wen & Huang (2022).

The ensemble combines:
- Logistic Regression (supervised)
- Decision Tree (supervised)
- Random Forest (supervised)
- Isolation Forest (unsupervised)

Using weighted averaging with optimized weights.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import joblib

from src.models import SupervisedModel, UnsupervisedAnomalyModel, ModelFactory
from src.config import ENSEMBLE_WEIGHTS, FRAUD_THRESHOLD, MODEL_DIR


class HybridEnsemble:
    """
    Hybrid ensemble combining supervised and unsupervised models
    
    Key Improvements over Wen & Huang (2022):
    - Uses multiple supervised models (not just Decision Tree)
    - Weighted averaging instead of simple 0.5 averaging
    - Better integration of supervised and unsupervised predictions
    """
    
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Initialize hybrid ensemble
        
        Args:
            weights: Custom weights for each model (optional)
        """
        self.models = ModelFactory.create_all_models()
        self.weights = weights or ENSEMBLE_WEIGHTS
        self.is_fitted = False
        
        # Validate weights
        self._validate_weights()
    
    def _validate_weights(self):
        """Ensure weights sum to 1.0"""
        total_weight = sum(self.weights.values())
        if not np.isclose(total_weight, 1.0):
            raise ValueError(f"Weights must sum to 1.0, got {total_weight}")
        
        # Ensure all models have weights
        for model_name in self.models.keys():
            if model_name not in self.weights:
                raise ValueError(f"Missing weight for model: {model_name}")
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Train all models in the ensemble
        
        Args:
            X: Training features
            y: Training labels (used only for supervised models)
        """
        print("\n" + "="*60)
        print("TRAINING HYBRID ENSEMBLE")
        print("="*60)
        
        # Train supervised models
        for model_name in ['logistic_regression', 'decision_tree', 'random_forest']:
            self.models[model_name].fit(X, y)
        
        # Train unsupervised model (no labels needed)
        self.models['isolation_forest'].fit(X)
        
        self.is_fitted = True
        print("\n✓ All models trained successfully!")
        print("="*60)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict fraud probabilities using weighted ensemble
        
        Args:
            X: Features
            
        Returns:
            Fraud probabilities (0-1 scale)
        """
        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted before prediction")
        
        # Get predictions from all models
        predictions = {}
        
        # Supervised models: get fraud probability
        for model_name in ['logistic_regression', 'decision_tree', 'random_forest']:
            predictions[model_name] = self.models[model_name].get_fraud_probability(X)
        
        # Unsupervised model: get anomaly score
        predictions['isolation_forest'] = self.models['isolation_forest'].get_anomaly_score(X)
        
        # Weighted ensemble
        ensemble_proba = np.zeros(len(X))
        for model_name, weight in self.weights.items():
            ensemble_proba += weight * predictions[model_name]
        
        return ensemble_proba
    
    def predict(self, X: pd.DataFrame, threshold: float = FRAUD_THRESHOLD) -> np.ndarray:
        """
        Predict fraud labels using threshold
        
        Args:
            X: Features
            threshold: Classification threshold
            
        Returns:
            Predicted labels (0=legitimate, 1=fraud)
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def get_individual_predictions(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Get predictions from each individual model
        
        Args:
            X: Features
            
        Returns:
            Dictionary mapping model names to their predictions
        """
        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted before prediction")
        
        predictions = {}
        
        # Supervised models
        for model_name in ['logistic_regression', 'decision_tree', 'random_forest']:
            predictions[model_name] = self.models[model_name].get_fraud_probability(X)
        
        # Unsupervised model
        predictions['isolation_forest'] = self.models['isolation_forest'].get_anomaly_score(X)
        
        return predictions
    
    def predict_single_application(
        self, 
        X: pd.DataFrame,
        return_details: bool = True
    ) -> Dict:
        """
        Predict fraud for a single application with detailed breakdown
        
        Args:
            X: Single application features (1 row DataFrame)
            return_details: Whether to return individual model predictions
            
        Returns:
            Dictionary with prediction details
        """
        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted before prediction")
        
        if len(X) != 1:
            raise ValueError("This method is for single application prediction only")
        
        # Get ensemble prediction
        fraud_proba = self.predict_proba(X)[0]
        fraud_label = int(fraud_proba >= FRAUD_THRESHOLD)
        
        result = {
            'fraud_probability': float(fraud_proba),
            'fraud_label': fraud_label,
            'classification': 'FRAUD' if fraud_label == 1 else 'LEGITIMATE',
            'confidence': float(abs(fraud_proba - 0.5) * 2)  # 0-1 scale
        }
        
        if return_details:
            # Get individual model predictions
            individual_preds = self.get_individual_predictions(X)
            result['individual_models'] = {
                name: float(pred[0]) for name, pred in individual_preds.items()
            }
            result['weights_used'] = self.weights
        
        return result
    
    def save(self, filepath: Optional[str] = None):
        """
        Save entire ensemble to disk
        
        Args:
            filepath: Path to save ensemble (optional)
        """
        if filepath is None:
            filepath = MODEL_DIR / "hybrid_ensemble.pkl"
        
        # Save each model
        for model_name, model in self.models.items():
            model_path = MODEL_DIR / f"{model_name}_model.pkl"
            model.save(model_path)
        
        # Save ensemble metadata
        metadata = {
            'weights': self.weights,
            'is_fitted': self.is_fitted,
            'model_names': list(self.models.keys())
        }
        joblib.dump(metadata, filepath)
        
        print(f"Ensemble saved to {MODEL_DIR}")
    
    def load(self, filepath: Optional[str] = None):
        """
        Load entire ensemble from disk
        
        Args:
            filepath: Path to load ensemble from (optional)
        """
        if filepath is None:
            filepath = MODEL_DIR / "hybrid_ensemble.pkl"
        
        # Load metadata
        metadata = joblib.load(filepath)
        self.weights = metadata['weights']
        self.is_fitted = metadata['is_fitted']
        
        # Load each model
        for model_name in metadata['model_names']:
            model_path = MODEL_DIR / f"{model_name}_model.pkl"
            self.models[model_name].load(model_path)
        
        print(f"Ensemble loaded from {MODEL_DIR}")


class WenHuangBaseline:
    """
    Implementation of Wen & Huang (2022) baseline method
    for comparison purposes
    
    Uses simple averaging: (Decision Tree + Isolation Forest) / 2
    """
    
    def __init__(self):
        """Initialize baseline with Decision Tree and Isolation Forest"""
        self.decision_tree = SupervisedModel('decision_tree')
        self.isolation_forest = UnsupervisedAnomalyModel()
        self.is_fitted = False
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Train both models
        
        Args:
            X: Training features
            y: Training labels
        """
        print("Training Wen & Huang (2022) Baseline...")
        self.decision_tree.fit(X, y)
        self.isolation_forest.fit(X)
        self.is_fitted = True
        print("Baseline training complete.")
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict using simple averaging
        
        Args:
            X: Features
            
        Returns:
            Fraud probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        dt_proba = self.decision_tree.get_fraud_probability(X)
        if_score = self.isolation_forest.get_anomaly_score(X)
        
        # Simple averaging (Wen & Huang 2022)
        return (dt_proba + if_score) / 2
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        Predict fraud labels
        
        Args:
            X: Features
            threshold: Classification threshold
            
        Returns:
            Predicted labels
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


if __name__ == "__main__":
    # Test ensemble
    print("Testing Hybrid Ensemble...")
    
    # Create sample data
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=1000, 
        n_features=20, 
        n_informative=15,
        n_redundant=5,
        random_state=42
    )
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    y = pd.Series(y)
    
    # Train and test ensemble
    print("\n1. Testing Hybrid Ensemble:")
    ensemble = HybridEnsemble()
    ensemble.fit(X, y)
    
    # Test predictions
    sample = X.iloc[:1]
    result = ensemble.predict_single_application(sample)
    print(f"\nSingle application prediction:")
    print(f"  Fraud Probability: {result['fraud_probability']:.3f}")
    print(f"  Classification: {result['classification']}")
    print(f"  Individual Models:")
    for model, score in result['individual_models'].items():
        print(f"    {model}: {score:.3f}")
    
    # Test baseline
    print("\n2. Testing Wen & Huang Baseline:")
    baseline = WenHuangBaseline()
    baseline.fit(X, y)
    baseline_proba = baseline.predict_proba(sample)[0]
    print(f"  Baseline Fraud Probability: {baseline_proba:.3f}")
    
    print("\n✓ All ensemble tests passed!")
