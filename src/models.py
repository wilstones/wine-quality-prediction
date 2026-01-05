"""
Wine Quality Prediction Models

This module contains implementations of various machine learning models
for predicting wine quality based on physicochemical properties.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    confusion_matrix,
    roc_auc_score,
    f1_score
)
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.ensemble import RandomForestClassifier
from scipy.optimize import minimize
from scipy.special import expit
import joblib
import warnings
warnings.filterwarnings('ignore')


class CustomLogisticRegression:
    """
    Custom implementation of Logistic Regression with gradient descent
    """
    
    def __init__(self, learning_rate=0.01, max_iter=1000, tol=1e-4):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.weights = None
        self.bias = None
        self.losses = []
        
    def sigmoid(self, z):
        """Compute sigmoid activation"""
        return expit(z)
    
    def compute_loss(self, y_true, y_pred):
        """Compute binary cross-entropy loss"""
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    def fit(self, X, y):
        """Train the logistic regression model"""
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent
        for iteration in range(self.max_iter):
            # Forward propagation
            z = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(z)
            
            # Compute loss
            loss = self.compute_loss(y, y_pred)
            self.losses.append(loss)
            
            # Backward propagation
            dz = y_pred - y
            dw = (1 / n_samples) * np.dot(X.T, dz)
            db = (1 / n_samples) * np.sum(dz)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Check convergence
            if iteration > 0 and abs(self.losses[-1] - self.losses[-2]) < self.tol:
                print(f"Converged at iteration {iteration}")
                break
    
    def predict_proba(self, X):
        """Predict probability scores"""
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)
    
    def predict(self, X):
        """Predict binary labels"""
        return (self.predict_proba(X) >= 0.5).astype(int)


class WineQualityPredictor:
    """
    Main class for wine quality prediction with multiple model options
    """
    
    def __init__(self, model_type='logistic_regression'):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def _initialize_model(self):
        """Initialize the specified model type"""
        if self.model_type == 'custom_logistic':
            self.model = CustomLogisticRegression(learning_rate=0.1, max_iter=1000)
        elif self.model_type == 'logistic_regression':
            self.model = SklearnLR(max_iter=1000, random_state=42)
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def fit(self, X, y):
        """Train the model"""
        self._initialize_model()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        return self
    
    def predict(self, X):
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X_scaled = self.scaler.transform(X)
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_scaled)
        else:
            # For custom implementation
            proba = self.model.predict_proba(X_scaled)
            return np.column_stack([1 - proba, proba])
    
    def evaluate(self, X, y):
        """Evaluate model performance"""
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'f1_score': f1_score(y, y_pred),
            'roc_auc': roc_auc_score(y, y_proba),
            'classification_report': classification_report(y, y_pred),
            'confusion_matrix': confusion_matrix(y, y_pred)
        }
        
        return metrics
    
    def cross_validate(self, X, y, cv=5):
        """Perform cross-validation"""
        self._initialize_model()
        X_scaled = self.scaler.fit_transform(X)
        
        scores = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='accuracy')
        
        return {
            'mean_accuracy': scores.mean(),
            'std_accuracy': scores.std(),
            'all_scores': scores
        }
    
    def save_model(self, filepath):
        """Save the trained model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'model_type': self.model_type
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath):
        """Load a saved model"""
        model_data = joblib.load(filepath)
        
        predictor = cls(model_type=model_data['model_type'])
        predictor.model = model_data['model']
        predictor.scaler = model_data['scaler']
        predictor.is_fitted = True
        
        return predictor
    
    def get_feature_importance(self, feature_names=None):
        """Get feature importance scores"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        if self.model_type in ['logistic_regression', 'custom_logistic']:
            # For logistic regression, use coefficients
            if hasattr(self.model, 'coef_'):
                importance = np.abs(self.model.coef_[0])
            else:
                importance = np.abs(self.model.weights)
        elif self.model_type == 'random_forest':
            importance = self.model.feature_importances_
        else:
            return None
        
        if feature_names is not None:
            return dict(zip(feature_names, importance))
        
        return importance


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Train and evaluate multiple models
    """
    results = {}
    
    model_types = ['custom_logistic', 'logistic_regression', 'random_forest']
    
    for model_type in model_types:
        print(f"\nTraining {model_type}...")
        
        # Initialize and train model
        predictor = WineQualityPredictor(model_type=model_type)
        predictor.fit(X_train, y_train)
        
        # Evaluate
        metrics = predictor.evaluate(X_test, y_test)
        
        # Store results
        results[model_type] = {
            'model': predictor,
            'metrics': metrics,
            'accuracy': metrics['accuracy'],
            'f1_score': metrics['f1_score'],
            'roc_auc': metrics['roc_auc']
        }
        
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    
    return results


if __name__ == "__main__":
    # Example usage
    print("Wine Quality Prediction Model")
    print("=" * 50)
    
    # Load your data here
    # df = pd.read_csv('data/wine_quality.csv')
    # X = df.drop('quality', axis=1).values
    # y = df['quality'].values
    
    # Example with synthetic data
    np.random.seed(42)
    X = np.random.randn(1000, 10)
    y = np.random.randint(0, 2, 1000)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train and evaluate models
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # Print best model
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    print(f"\nBest Model: {best_model[0]} with accuracy: {best_model[1]['accuracy']:.4f}")
