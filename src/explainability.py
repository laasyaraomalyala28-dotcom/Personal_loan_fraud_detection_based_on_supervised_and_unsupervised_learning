"""
Model Explainability Module

Provides SHAP-based explanations for fraud detection predictions.
Implements both global and local explainability to meet regulatory transparency requirements.

Key Features:
- Global feature importance
- Local explanations for individual predictions
- Waterfall plots for single predictions
- Summary plots for overall model behavior
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from typing import Optional, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

from src.config import SHAP_BACKGROUND_SAMPLES, SHAP_MAX_DISPLAY, FIGURE_SIZE, DPI


class SHAPExplainer:
    """
    Provides SHAP-based explanations for model predictions
    """
    
    def __init__(self, model, X_background: pd.DataFrame):
        """
        Initialize SHAP explainer
        
        Args:
            model: Trained model (must have predict method)
            X_background: Background dataset for SHAP (sampled from training data)
        """
        self.model = model
        
        # Sample background data if too large
        if len(X_background) > SHAP_BACKGROUND_SAMPLES:
            self.X_background = X_background.sample(
                n=SHAP_BACKGROUND_SAMPLES,
                random_state=42
            )
        else:
            self.X_background = X_background
        
        # Initialize SHAP explainer
        print("Initializing SHAP explainer...")
        self.explainer = self._create_explainer()
        print("SHAP explainer ready.")
    
    def _create_explainer(self):
        """Create appropriate SHAP explainer based on model type"""
        # Use KernelExplainer for model-agnostic explanations
        # This works with any model that has a predict method
        def model_predict(X):
            """Wrapper for model prediction"""
            if hasattr(self.model, 'predict_proba'):
                # For ensemble, use predict_proba
                proba = self.model.predict_proba(pd.DataFrame(X, columns=self.X_background.columns))
                return proba
            else:
                # For other models
                return self.model.predict(pd.DataFrame(X, columns=self.X_background.columns))
        
        return shap.KernelExplainer(model_predict, self.X_background)
    
    def explain_prediction(
        self,
        X: pd.DataFrame,
        feature_names: Optional[list] = None
    ) -> shap.Explanation:
        """
        Generate SHAP values for predictions
        
        Args:
            X: Features to explain
            feature_names: Names of features (optional)
            
        Returns:
            SHAP Explanation object
        """
        print("Computing SHAP values...")
        shap_values = self.explainer.shap_values(X)
        print("SHAP values computed.")
        
        return shap_values
    
    def plot_waterfall(
        self,
        X: pd.DataFrame,
        index: int = 0,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot waterfall chart for a single prediction
        Shows how each feature contributes to the final prediction
        
        Args:
            X: Features
            index: Index of the sample to explain
            save_path: Path to save plot (optional)
            
        Returns:
            Matplotlib figure
        """
        # Get SHAP values for single instance
        shap_values = self.explain_prediction(X.iloc[index:index+1])
        
        # Create waterfall plot
        fig = plt.figure(figsize=FIGURE_SIZE, dpi=DPI)
        
        if isinstance(shap_values, list):
            # For multi-class, use fraud class (class 1)
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[1][0],
                    base_values=self.explainer.expected_value[1],
                    data=X.iloc[index].values,
                    feature_names=X.columns.tolist()
                )
            )
        else:
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=self.explainer.expected_value,
                    data=X.iloc[index].values,
                    feature_names=X.columns.tolist()
                )
            )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
            print(f"Waterfall plot saved to {save_path}")
        
        return fig
    
    def plot_force(
        self,
        X: pd.DataFrame,
        index: int = 0
    ):
        """
        Plot force plot for a single prediction
        Interactive visualization of feature contributions
        
        Args:
            X: Features
            index: Index of the sample to explain
        """
        # Get SHAP values for single instance
        shap_values = self.explain_prediction(X.iloc[index:index+1])
        
        if isinstance(shap_values, list):
            # For multi-class, use fraud class
            shap.force_plot(
                self.explainer.expected_value[1],
                shap_values[1][0],
                X.iloc[index],
                matplotlib=True
            )
        else:
            shap.force_plot(
                self.explainer.expected_value,
                shap_values[0],
                X.iloc[index],
                matplotlib=True
            )
    
    def plot_summary(
        self,
        X: pd.DataFrame,
        max_display: int = SHAP_MAX_DISPLAY,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot summary of SHAP values across all samples
        Shows global feature importance
        
        Args:
            X: Features
            max_display: Maximum features to display
            save_path: Path to save plot (optional)
            
        Returns:
            Matplotlib figure
        """
        # Get SHAP values
        shap_values = self.explain_prediction(X)
        
        # Create summary plot
        fig = plt.figure(figsize=(12, 8), dpi=DPI)
        
        if isinstance(shap_values, list):
            # For multi-class, use fraud class
            shap.summary_plot(
                shap_values[1],
                X,
                max_display=max_display,
                show=False
            )
        else:
            shap.summary_plot(
                shap_values,
                X,
                max_display=max_display,
                show=False
            )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
            print(f"Summary plot saved to {save_path}")
        
        return fig
    
    def get_feature_importance(
        self,
        X: pd.DataFrame,
        top_n: int = 10
    ) -> pd.DataFrame:
        """
        Get global feature importance based on mean absolute SHAP values
        
        Args:
            X: Features
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        # Get SHAP values
        shap_values = self.explain_prediction(X)
        
        if isinstance(shap_values, list):
            # For multi-class, use fraud class
            shap_values = shap_values[1]
        
        # Calculate mean absolute SHAP value for each feature
        feature_importance = np.abs(shap_values).mean(axis=0)
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def explain_single_prediction(
        self,
        X: pd.DataFrame,
        fraud_probability: float
    ) -> Dict:
        """
        Generate comprehensive explanation for a single prediction
        
        Args:
            X: Single application features (1 row)
            fraud_probability: Predicted fraud probability
            
        Returns:
            Dictionary with explanation details
        """
        if len(X) != 1:
            raise ValueError("This method is for single prediction only")
        
        # Get SHAP values
        shap_values = self.explain_prediction(X)
        
        if isinstance(shap_values, list):
            shap_values_fraud = shap_values[1][0]
        else:
            shap_values_fraud = shap_values[0]
        
        # Get top contributing features
        feature_contributions = pd.DataFrame({
            'feature': X.columns,
            'value': X.iloc[0].values,
            'shap_value': shap_values_fraud,
            'abs_shap_value': np.abs(shap_values_fraud)
        }).sort_values('abs_shap_value', ascending=False)
        
        # Separate positive and negative contributions
        top_fraud_indicators = feature_contributions[
            feature_contributions['shap_value'] > 0
        ].head(5)
        
        top_legitimate_indicators = feature_contributions[
            feature_contributions['shap_value'] < 0
        ].head(5)
        
        explanation = {
            'fraud_probability': fraud_probability,
            'top_fraud_indicators': top_fraud_indicators.to_dict('records'),
            'top_legitimate_indicators': top_legitimate_indicators.to_dict('records'),
            'all_feature_contributions': feature_contributions.to_dict('records')
        }
        
        return explanation
    
    def generate_text_explanation(
        self,
        explanation: Dict
    ) -> str:
        """
        Generate human-readable text explanation
        
        Args:
            explanation: Explanation dictionary from explain_single_prediction
            
        Returns:
            Text explanation
        """
        fraud_prob = explanation['fraud_probability']
        
        text = f"Fraud Risk Assessment\n"
        text += f"{'='*50}\n\n"
        text += f"Predicted Fraud Probability: {fraud_prob:.1%}\n"
        text += f"Classification: {'FRAUD' if fraud_prob >= 0.5 else 'LEGITIMATE'}\n\n"
        
        text += "Top Fraud Indicators (increasing fraud risk):\n"
        text += "-" * 50 + "\n"
        for i, indicator in enumerate(explanation['top_fraud_indicators'], 1):
            feature = indicator['feature'].replace('_', ' ').title()
            value = indicator['value']
            impact = indicator['shap_value']
            text += f"{i}. {feature}: {value:.2f} (impact: +{impact:.3f})\n"
        
        text += "\nTop Legitimate Indicators (decreasing fraud risk):\n"
        text += "-" * 50 + "\n"
        for i, indicator in enumerate(explanation['top_legitimate_indicators'], 1):
            feature = indicator['feature'].replace('_', ' ').title()
            value = indicator['value']
            impact = indicator['shap_value']
            text += f"{i}. {feature}: {value:.2f} (impact: {impact:.3f})\n"
        
        return text


def create_explainer(
    model,
    X_train: pd.DataFrame
) -> SHAPExplainer:
    """
    Convenience function to create SHAP explainer
    
    Args:
        model: Trained model
        X_train: Training data for background samples
        
    Returns:
        SHAPExplainer instance
    """
    return SHAPExplainer(model, X_train)


if __name__ == "__main__":
    # Test explainability
    print("Testing SHAP Explainability...")
    
    # Create sample data
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=500, n_features=10, random_state=42)
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
    
    # Train simple model
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X[:400], y[:400])
    
    # Create explainer
    print("\nCreating explainer...")
    explainer = SHAPExplainer(model, X[:100])
    
    # Test single prediction explanation
    print("\nTesting single prediction explanation...")
    sample = X.iloc[400:401]
    pred_proba = model.predict_proba(sample)[0, 1]
    
    explanation = explainer.explain_single_prediction(sample, pred_proba)
    text_explanation = explainer.generate_text_explanation(explanation)
    print(text_explanation)
    
    print("\n✓ All explainability tests passed!")
