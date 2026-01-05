"""
Visualization Module for Wine Quality Prediction

This module contains functions for creating various visualizations
for data exploration and model evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_data_distribution(df, figsize=(15, 10)):
    """
    Plot distribution of all numerical features
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    figsize : tuple
        Figure size
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    n_cols = len(numeric_cols)
    n_rows = (n_cols + 2) // 3
    
    fig, axes = plt.subplots(n_rows, 3, figsize=figsize)
    axes = axes.flatten()
    
    for i, col in enumerate(numeric_cols):
        axes[i].hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
        axes[i].set_title(f'Distribution of {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')
        axes[i].grid(True, alpha=0.3)
    
    # Hide extra subplots
    for i in range(n_cols, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(df, figsize=(12, 10), annot=True):
    """
    Plot correlation matrix heatmap
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    figsize : tuple
        Figure size
    annot : bool
        Whether to annotate cells with values
    """
    plt.figure(figsize=figsize)
    
    # Calculate correlation matrix
    corr_matrix = df.select_dtypes(include=[np.number]).corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix), k=1)
    
    # Create heatmap
    sns.heatmap(corr_matrix, mask=mask, annot=annot, fmt='.2f',
                cmap='coolwarm', center=0, square=True,
                linewidths=1, cbar_kws={"shrink": 0.8})
    
    plt.title('Feature Correlation Matrix', fontsize=16)
    plt.tight_layout()
    plt.show()


def plot_feature_importance(importance_dict, top_n=10, figsize=(10, 6)):
    """
    Plot feature importance scores
    
    Parameters:
    -----------
    importance_dict : dict
        Dictionary of feature names and importance scores
    top_n : int
        Number of top features to display
    figsize : tuple
        Figure size
    """
    # Sort features by importance
    sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, scores = zip(*sorted_features)
    
    plt.figure(figsize=figsize)
    bars = plt.barh(range(len(features)), scores, color='skyblue', edgecolor='navy')
    plt.yticks(range(len(features)), features)
    plt.xlabel('Importance Score', fontsize=12)
    plt.title(f'Top {top_n} Feature Importance', fontsize=14)
    plt.grid(True, alpha=0.3, axis='x')
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        plt.text(bar.get_width(), bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', ha='left', va='center')
    
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true, y_pred, labels=['Low Quality', 'High Quality'], 
                         figsize=(8, 6), normalize=False):
    """
    Plot confusion matrix
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    labels : list
        Class labels
    figsize : tuple
        Figure size
    normalize : bool
        Whether to normalize values
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        fmt = 'd'
    
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                square=True, cbar_kws={"shrink": 0.8})
    
    plt.title('Confusion Matrix', fontsize=14)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true, y_proba, figsize=(8, 6)):
    """
    Plot ROC curve
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_proba : array-like
        Predicted probabilities
    figsize : tuple
        Figure size
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=figsize)
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC Curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
             label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_learning_curve(losses, title='Training Loss', figsize=(10, 6)):
    """
    Plot learning curve (loss over iterations)
    
    Parameters:
    -----------
    losses : list
        Loss values over iterations
    title : str
        Plot title
    figsize : tuple
        Figure size
    """
    plt.figure(figsize=figsize)
    plt.plot(losses, linewidth=2, color='darkblue')
    plt.title(title, fontsize=14)
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Add min loss annotation
    min_loss = min(losses)
    min_idx = losses.index(min_loss)
    plt.annotate(f'Min Loss: {min_loss:.4f}',
                xy=(min_idx, min_loss), xytext=(min_idx + 50, min_loss + 0.01),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=10)
    
    plt.tight_layout()
    plt.show()


def plot_model_comparison(results_dict, metrics=['accuracy', 'f1_score', 'roc_auc'], 
                         figsize=(12, 6)):
    """
    Plot comparison of multiple models
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with model names as keys and metrics as values
    metrics : list
        Metrics to compare
    figsize : tuple
        Figure size
    """
    models = list(results_dict.keys())
    n_models = len(models)
    n_metrics = len(metrics)
    
    # Prepare data
    data = {metric: [results_dict[model]['metrics'][metric] 
                    for model in models] for metric in metrics}
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(n_models)
    width = 0.25
    multiplier = 0
    
    for metric, values in data.items():
        offset = width * multiplier
        bars = ax.bar(x + offset, values, width, label=metric.upper())
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom')
        
        multiplier += 1
    
    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14)
    ax.set_xticks(x + width)
    ax.set_xticklabels(models)
    ax.legend(loc='upper left')
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()


def plot_residuals(y_true, y_pred, figsize=(12, 5)):
    """
    Plot residual analysis
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    figsize : tuple
        Figure size
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.5, edgecolors='k', linewidth=0.5)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel('Predicted Values')
    axes[0].set_ylabel('Residuals')
    axes[0].set_title('Residuals vs Predicted')
    axes[0].grid(True, alpha=0.3)
    
    # Histogram of residuals
    axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Residuals')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Residuals')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_class_distribution(y, labels=['Low Quality', 'High Quality'], figsize=(8, 6)):
    """
    Plot class distribution
    
    Parameters:
    -----------
    y : array-like
        Target labels
    labels : list
        Class labels
    figsize : tuple
        Figure size
    """
    unique, counts = np.unique(y, return_counts=True)
    
    plt.figure(figsize=figsize)
    colors = ['lightcoral', 'lightgreen']
    wedges, texts, autotexts = plt.pie(counts, labels=labels, colors=colors,
                                        autopct='%1.1f%%', startangle=90)
    
    # Make percentage text bold
    for autotext in autotexts:
        autotext.set_weight('bold')
        autotext.set_fontsize(12)
    
    plt.title('Class Distribution', fontsize=14)
    plt.axis('equal')
    
    # Add legend with counts
    legend_labels = [f'{label}: {count}' for label, count in zip(labels, counts)]
    plt.legend(legend_labels, loc='upper right')
    
    plt.tight_layout()
    plt.show()


def create_evaluation_report(y_true, y_pred, y_proba=None, model_name='Model', 
                            save_path=None):
    """
    Create comprehensive evaluation report with multiple plots
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_proba : array-like
        Predicted probabilities (optional)
    model_name : str
        Name of the model
    save_path : str
        Path to save the figure (optional)
    """
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(f'{model_name} - Evaluation Report', fontsize=16)
    
    # Confusion Matrix
    ax1 = plt.subplot(2, 3, 1)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
    ax1.set_title('Confusion Matrix')
    ax1.set_ylabel('True Label')
    ax1.set_xlabel('Predicted Label')
    
    # Normalized Confusion Matrix
    ax2 = plt.subplot(2, 3, 2)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', ax=ax2)
    ax2.set_title('Normalized Confusion Matrix')
    ax2.set_ylabel('True Label')
    ax2.set_xlabel('Predicted Label')
    
    # ROC Curve (if probabilities are provided)
    if y_proba is not None:
        ax3 = plt.subplot(2, 3, 3)
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        ax3.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC (AUC = {roc_auc:.2f})')
        ax3.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax3.set_xlim([0.0, 1.0])
        ax3.set_ylim([0.0, 1.05])
        ax3.set_xlabel('False Positive Rate')
        ax3.set_ylabel('True Positive Rate')
        ax3.set_title('ROC Curve')
        ax3.legend(loc="lower right")
        ax3.grid(True, alpha=0.3)
    
    # Prediction Distribution
    ax4 = plt.subplot(2, 3, 4)
    ax4.hist([y_true, y_pred], label=['True', 'Predicted'], 
             bins=2, alpha=0.7, edgecolor='black')
    ax4.set_title('Label Distribution')
    ax4.set_xlabel('Class')
    ax4.set_ylabel('Count')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Classification Metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    ax5 = plt.subplot(2, 3, 5)
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred)
    }
    
    bars = ax5.bar(metrics.keys(), metrics.values(), color='skyblue', edgecolor='navy')
    ax5.set_ylim([0, 1.1])
    ax5.set_title('Classification Metrics')
    ax5.set_ylabel('Score')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, (_, val) in zip(bars, metrics.items()):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Report saved to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Example usage with synthetic data
    print("Wine Quality Visualization Examples")
    print("=" * 50)
    
    # Generate synthetic data for demonstration
    np.random.seed(42)
    
    # Binary classification example
    y_true = np.random.randint(0, 2, 100)
    y_pred = np.random.randint(0, 2, 100)
    y_proba = np.random.random(100)
    
    # Create evaluation report
    create_evaluation_report(y_true, y_pred, y_proba, model_name='Example Model')
