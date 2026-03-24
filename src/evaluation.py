"""
Model Evaluation Module

Provides comprehensive evaluation metrics and visualization for fraud detection models:
- Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion Matrix
- ROC Curve
- Performance Comparison
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report
)
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from src.config import EVALUATION_METRICS, FIGURE_SIZE, DPI


class ModelEvaluator:
    """
    Evaluates model performance with comprehensive metrics and visualizations
    """
    
    def __init__(self):
        """Initialize evaluator"""
        self.metrics = {}
        self.predictions = {}
    
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        model_name: str = "Model"
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (for ROC-AUC)
            model_name: Name of the model
            
        Returns:
            Dictionary of metric values
        """
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
        
        # ROC-AUC (if probabilities provided)
        if y_pred_proba is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            except ValueError:
                metrics['roc_auc'] = 0.0
        
        # Store for later use
        self.metrics[model_name] = metrics
        self.predictions[model_name] = {
            'y_true': y_true,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        return metrics
    
    def print_metrics(self, model_name: str):
        """
        Print metrics in a formatted way
        
        Args:
            model_name: Name of the model
        """
        if model_name not in self.metrics:
            print(f"No metrics found for {model_name}")
            return
        
        metrics = self.metrics[model_name]
        
        print(f"\n{'='*60}")
        print(f"EVALUATION METRICS: {model_name}")
        print('='*60)
        print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
        print(f"Recall:    {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        if 'roc_auc' in metrics:
            print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        print('='*60)
    
    def plot_confusion_matrix(
        self,
        model_name: str,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot confusion matrix
        
        Args:
            model_name: Name of the model
            save_path: Path to save plot (optional)
            
        Returns:
            Matplotlib figure
        """
        if model_name not in self.predictions:
            raise ValueError(f"No predictions found for {model_name}")
        
        y_true = self.predictions[model_name]['y_true']
        y_pred = self.predictions[model_name]['y_pred']
        
        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6), dpi=DPI)
        
        # Plot heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Legitimate', 'Fraud'],
            yticklabels=['Legitimate', 'Fraud'],
            ax=ax
        )
        
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title(f'Confusion Matrix: {model_name}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        return fig
    
    def plot_roc_curve(
        self,
        model_names: Optional[list] = None,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot ROC curve(s)
        
        Args:
            model_names: List of model names to plot (None = all)
            save_path: Path to save plot (optional)
            
        Returns:
            Matplotlib figure
        """
        if model_names is None:
            model_names = list(self.predictions.keys())
        
        # Create figure
        fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
        
        # Plot ROC curve for each model
        for model_name in model_names:
            if model_name not in self.predictions:
                continue
            
            y_true = self.predictions[model_name]['y_true']
            y_pred_proba = self.predictions[model_name]['y_pred_proba']
            
            if y_pred_proba is None:
                continue
            
            # Compute ROC curve
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            auc = roc_auc_score(y_true, y_pred_proba)
            
            # Plot
            ax.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc:.3f})')
        
        # Plot diagonal
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")
        
        return fig
    
    def plot_metrics_comparison(
        self,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot bar chart comparing metrics across models
        
        Args:
            save_path: Path to save plot (optional)
            
        Returns:
            Matplotlib figure
        """
        if not self.metrics:
            raise ValueError("No metrics to compare")
        
        # Prepare data
        model_names = list(self.metrics.keys())
        metric_names = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        data = []
        for metric in metric_names:
            values = [self.metrics[model].get(metric, 0) for model in model_names]
            data.append(values)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6), dpi=DPI)
        
        x = np.arange(len(model_names))
        width = 0.15
        multiplier = 0
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for i, (metric, values) in enumerate(zip(metric_names, data)):
            offset = width * multiplier
            ax.bar(x + offset, values, width, label=metric.replace('_', ' ').title(), color=colors[i])
            multiplier += 1
        
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
            print(f"Metrics comparison saved to {save_path}")
        
        return fig
    
    def generate_classification_report(
        self,
        model_name: str
    ) -> str:
        """
        Generate detailed classification report
        
        Args:
            model_name: Name of the model
            
        Returns:
            Classification report as string
        """
        if model_name not in self.predictions:
            raise ValueError(f"No predictions found for {model_name}")
        
        y_true = self.predictions[model_name]['y_true']
        y_pred = self.predictions[model_name]['y_pred']
        
        target_names = ['Legitimate', 'Fraud']
        report = classification_report(y_true, y_pred, target_names=target_names)
        
        return report
    
    def get_metrics_dataframe(self) -> pd.DataFrame:
        """
        Get all metrics as a DataFrame
        
        Returns:
            DataFrame with metrics for all models
        """
        if not self.metrics:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.metrics).T
        df.index.name = 'Model'
        
        # Round values
        df = df.round(4)
        
        # Convert to percentage for display
        for col in df.columns:
            if col != 'roc_auc':
                df[f'{col}_pct'] = (df[col] * 100).round(2)
        
        return df
    
    def compare_with_baseline(
        self,
        ensemble_metrics: Dict[str, float],
        baseline_metrics: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Compare ensemble with baseline (Wen & Huang 2022)
        
        Args:
            ensemble_metrics: Metrics from hybrid ensemble
            baseline_metrics: Metrics from baseline
            
        Returns:
            Dictionary of improvements (percentage points)
        """
        improvements = {}
        
        for metric in ensemble_metrics.keys():
            if metric in baseline_metrics:
                improvement = (ensemble_metrics[metric] - baseline_metrics[metric]) * 100
                improvements[f'{metric}_improvement'] = improvement
        
        return improvements
    
    def print_improvement_summary(
        self,
        improvements: Dict[str, float]
    ):
        """
        Print improvement summary
        
        Args:
            improvements: Dictionary of improvements
        """
        print("\n" + "="*60)
        print("IMPROVEMENT OVER WEN & HUANG (2022) BASELINE")
        print("="*60)
        
        for metric, value in improvements.items():
            metric_name = metric.replace('_improvement', '').replace('_', ' ').title()
            sign = '+' if value >= 0 else ''
            print(f"{metric_name}: {sign}{value:.2f} percentage points")
        
        print("="*60)


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model"
) -> Dict[str, float]:
    """
    Convenience function to evaluate a single model
    
    Args:
        model: Trained model with predict and predict_proba methods
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model
        
    Returns:
        Dictionary of metrics
    """
    evaluator = ModelEvaluator()
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
    
    # Evaluate
    metrics = evaluator.evaluate(y_test, y_pred, y_pred_proba, model_name)
    evaluator.print_metrics(model_name)
    
    return metrics


if __name__ == "__main__":
    # Test evaluation
    print("Testing Model Evaluation...")
    
    # Create sample predictions
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.randint(0, 2, n_samples)
    y_pred = np.random.randint(0, 2, n_samples)
    y_pred_proba = np.random.rand(n_samples)
    
    # Test evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate model
    metrics = evaluator.evaluate(y_true, y_pred, y_pred_proba, "Test Model")
    evaluator.print_metrics("Test Model")
    
    # Test plots
    print("\nGenerating plots...")
    fig_cm = evaluator.plot_confusion_matrix("Test Model")
    fig_roc = evaluator.plot_roc_curve()
    
    print("\n✓ All evaluation tests passed!")
    plt.close('all')
