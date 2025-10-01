import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score
import xgboost as xgb
import joblib

class ChurnPredictor:
    def __init__(self):
        self.models = {
            'logistic_regression': LogisticRegression(random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'gradient_boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'xgboost': xgb.XGBClassifier(random_state=42)
        }
        self.best_model = None
        self.feature_importance = None
        
    def train_models(self, X_train, X_test, y_train, y_test):
        """Train multiple models and select the best one"""
        best_score = 0
        best_model_name = None
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = roc_auc_score(y_test, y_pred)
            
            print(f"{name} - AUC Score: {score:.4f}")
            
            if score > best_score:
                best_score = score
                best_model_name = name
                self.best_model = model
        
        print(f"\nBest model: {best_model_name} with AUC: {best_score:.4f}")
        
        # Feature importance for tree-based models
        if hasattr(self.best_model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
        
        return self.best_model
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate the best model"""
        if self.best_model is None:
            raise ValueError("No model trained yet")
            
        y_pred = self.best_model.predict(X_test)
        y_pred_proba = self.best_model.predict_proba(X_test)[:, 1]
        
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        print(f"AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
        
        return y_pred, y_pred_proba
    
    def predict_churn_probability(self, customer_data):
        """Predict churn probability for new customers"""
        if self.best_model is None:
            raise ValueError("No model trained yet")
            
        return self.best_model.predict_proba(customer_data)[:, 1]
    
    def save_model(self, filepath):
        """Save the trained model"""
        if self.best_model is None:
            raise ValueError("No model trained yet")
            
        joblib.dump(self.best_model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        self.best_model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")