import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self):
        """Load and merge all data sources"""
        try:
            self.customers = pd.read_csv('data/customer_data.csv')
            self.transactions = pd.read_csv('data/transaction_data.csv')
            self.products = pd.read_csv('data/product_data.csv')
            print("Data loaded successfully")
        except Exception as e:
            print(f"Error loading data: {e}")
            
    def preprocess_customer_data(self):
        """Preprocess customer data for churn prediction"""
        df = self.customers.copy()
        
        # Handle missing values
        df = df.fillna({
            'monthly_charges': df['monthly_charges'].median(),
            'total_charges': df['total_charges'].median(),
            'support_calls': 0
        })
        
        # Encode categorical variables
        categorical_cols = ['gender', 'contract_type', 'payment_method']
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
            df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
        
        # Feature engineering
        df['avg_support_calls_per_month'] = df['support_calls'] / np.maximum(df['tenure'], 1)
        df['value_per_month'] = df['total_charges'] / np.maximum(df['tenure'], 1)
        df['login_frequency'] = 1 / df['last_login_days']
        
        return df
    
    def prepare_churn_data(self):
        """Prepare data for churn prediction model"""
        df = self.preprocess_customer_data()
        
        # Select features for model
        feature_cols = ['age', 'tenure', 'monthly_charges', 'total_charges', 
                       'support_calls', 'last_login_days', 'gender', 
                       'contract_type', 'payment_method', 'avg_support_calls_per_month',
                       'value_per_month', 'login_frequency']
        
        X = df[feature_cols]
        y = df['churn']
        
        # Scale numerical features
        numerical_cols = ['age', 'tenure', 'monthly_charges', 'total_charges', 
                         'support_calls', 'last_login_days', 'avg_support_calls_per_month',
                         'value_per_month', 'login_frequency']
        
        X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
        
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    def preprocess_transaction_data(self):
        """Preprocess transaction data for sales analysis"""
        df = self.transactions.copy()
        df['date'] = pd.to_datetime(df['date'])
        df['month'] = df['date'].dt.to_period('M')
        df['quarter'] = df['date'].dt.to_period('Q')
        df['year'] = df['date'].dt.year
        
        # Merge with product data
        df = df.merge(self.products[['product_id', 'product_name', 'category']], 
                     left_on='product_category', right_on='category', how='left')
        
        return df