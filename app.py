import streamlit as st
from src.data_preprocessing import DataPreprocessor
from src.churn_model import ChurnPredictor
from src.sales_analysis import SalesAnalyzer
from src.dashboard import ChurnDashboard
import joblib
import os

def main():
    # Initialize components
    preprocessor = DataPreprocessor()
    churn_predictor = ChurnPredictor()
    
    # Load and preprocess data
    preprocessor.load_data()
    
    # Check if model exists, otherwise train new one
    if os.path.exists('models/churn_model.pkl') and os.path.exists('models/scaler.pkl'):
        print("Loading existing model...")
        churn_predictor.load_model('models/churn_model.pkl')
        preprocessor.scaler = joblib.load('models/scaler.pkl')
    else:
        print("Training new model...")
        X_train, X_test, y_train, y_test = preprocessor.prepare_churn_data()
        churn_predictor.train_models(X_train, X_test, y_train, y_test)
        
        # Save model and scaler
        os.makedirs('models', exist_ok=True)
        churn_predictor.save_model('models/churn_model.pkl')
        joblib.dump(preprocessor.scaler, 'models/scaler.pkl')
    
    # Initialize sales analyzer
    transactions_processed = preprocessor.preprocess_transaction_data()
    sales_analyzer = SalesAnalyzer(transactions_processed, preprocessor.customers)
    
    # Run dashboard
    dashboard = ChurnDashboard(preprocessor, churn_predictor, sales_analyzer)
    dashboard.run_dashboard()

if __name__ == "__main__":
    main()