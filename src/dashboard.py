import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

class ChurnDashboard:
    def __init__(self, preprocessor, churn_predictor, sales_analyzer):
        self.preprocessor = preprocessor
        self.churn_predictor = churn_predictor
        self.sales_analyzer = sales_analyzer
        
    def run_dashboard(self):
        """Run the Streamlit dashboard"""
        st.set_page_config(page_title="Customer Churn & Sales Dashboard", layout="wide")
        
        st.title("📊 Customer Churn Prediction & Sales Analytics Dashboard")
        
        # Sidebar
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox("Choose a page", 
                                  ["Overview", "Churn Analysis", "Sales Analytics", "Customer Segments", "Predict Churn"])
        
        if page == "Overview":
            self.show_overview()
        elif page == "Churn Analysis":
            self.show_churn_analysis()
        elif page == "Sales Analytics":
            self.show_sales_analytics()
        elif page == "Customer Segments":
            self.show_customer_segments()
        elif page == "Predict Churn":
            self.show_prediction_interface()
    
    def show_overview(self):
        """Show dashboard overview"""
        st.header("Business Overview")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_revenue = self.sales_analyzer.transactions['amount'].sum()
            st.metric("Total Revenue", f"${total_revenue:,.2f}")
        
        with col2:
            total_customers = self.preprocessor.customers['customer_id'].nunique()
            st.metric("Total Customers", f"{total_customers:,}")
        
        with col3:
            churn_rate = self.preprocessor.customers['churn'].mean() * 100
            st.metric("Churn Rate", f"{churn_rate:.2f}%")
        
        with col4:
            avg_transaction = self.sales_analyzer.transactions['amount'].mean()
            st.metric("Avg Transaction", f"${avg_transaction:.2f}")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Monthly Sales Trend")
            monthly_sales = self.sales_analyzer.monthly_sales_trend()
            fig = px.line(x=monthly_sales.index.astype(str), y=monthly_sales.values,
                         labels={'x': 'Month', 'y': 'Sales ($)'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Churn Distribution")
            churn_data = self.preprocessor.customers['churn'].value_counts()
            fig = px.pie(values=churn_data.values, names=['Active', 'Churned'],
                        title="Customer Churn Distribution")
            st.plotly_chart(fig, use_container_width=True)
    
    def show_churn_analysis(self):
        """Show churn analysis"""
        st.header("Churn Analysis")
        
        # Feature importance
        if self.churn_predictor.feature_importance is not None:
            st.subheader("Feature Importance for Churn Prediction")
            fig = px.bar(self.churn_predictor.feature_importance.head(10),
                        x='importance', y='feature', orientation='h')
            st.plotly_chart(fig, use_container_width=True)
        
        # Churn by segments
        st.subheader("Churn by Customer Segments")
        col1, col2 = st.columns(2)
        
        with col1:
            churn_by_contract = self.preprocessor.customers.groupby('contract_type')['churn'].mean()
            fig = px.bar(x=churn_by_contract.index, y=churn_by_contract.values,
                        labels={'x': 'Contract Type', 'y': 'Churn Rate'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            churn_by_payment = self.preprocessor.customers.groupby('payment_method')['churn'].mean()
            fig = px.bar(x=churn_by_payment.index, y=churn_by_payment.values,
                        labels={'x': 'Payment Method', 'y': 'Churn Rate'})
            st.plotly_chart(fig, use_container_width=True)
    
    def show_sales_analytics(self):
        """Show sales analytics"""
        st.header("Sales Analytics")
        
        # Top products
        st.subheader("Top Performing Products")
        top_products = self.sales_analyzer.top_products(10)
        fig = px.bar(top_products, x=top_products.index, y='total_revenue',
                    labels={'x': 'Product Category', 'y': 'Total Revenue ($)'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Sales by category
        st.subheader("Sales by Product Category")
        category_sales = self.sales_analyzer.transactions.groupby('product_category')['amount'].sum()
        fig = px.pie(values=category_sales.values, names=category_sales.index)
        st.plotly_chart(fig, use_container_width=True)
        
        # Revenue impact of churn
        st.subheader("Revenue Impact of Churn")
        churn_impact = self.sales_analyzer.churn_revenue_impact()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Revenue Lost to Churn", f"${churn_impact['total_revenue_lost']:,.2f}")
        with col2:
            st.metric("Churn Rate", f"{churn_impact['churn_rate']*100:.2f}%")
        with col3:
            st.metric("Avg Revenue per Churned Customer", 
                     f"${churn_impact['avg_revenue_per_churned_customer']:.2f}")
    
    def show_customer_segments(self):
        """Show customer segmentation"""
        st.header("Customer Segmentation")
        
        segments = self.sales_analyzer.customer_segmentation()
        
        st.subheader("Customer Segments Distribution")
        segment_counts = segments['segment'].value_counts()
        fig = px.pie(values=segment_counts.values, names=segment_counts.index)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("RFM Analysis")
        fig = px.scatter_3d(segments, x='recency', y='frequency', z='monetary',
                           color='segment', hover_name='customer_id')
        st.plotly_chart(fig, use_container_width=True)
    
    def show_prediction_interface(self):
        """Show churn prediction interface"""
        st.header("Predict Customer Churn")
        
        st.subheader("Enter Customer Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            tenure = st.number_input("Tenure (months)", min_value=1, max_value=120, value=12)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=600.0)
        
        with col2:
            support_calls = st.number_input("Support Calls", min_value=0, max_value=50, value=2)
            last_login_days = st.number_input("Days Since Last Login", min_value=1, max_value=365, value=7)
            contract_type = st.selectbox("Contract Type", ["Monthly", "Quarterly", "Yearly"])
            payment_method = st.selectbox("Payment Method", 
                                        ["Credit Card", "Debit Card", "Bank Transfer", "Digital Wallet"])
        
        if st.button("Predict Churn Probability"):
            # Prepare input data
            input_data = pd.DataFrame({
                'age': [age],
                'tenure': [tenure],
                'monthly_charges': [monthly_charges],
                'total_charges': [total_charges],
                'support_calls': [support_calls],
                'last_login_days': [last_login_days],
                'gender': [0],  # Default value
                'contract_type': [self.preprocessor.label_encoders['contract_type'].transform([contract_type])[0]],
                'payment_method': [self.preprocessor.label_encoders['payment_method'].transform([payment_method])[0]],
                'avg_support_calls_per_month': [support_calls / max(tenure, 1)],
                'value_per_month': [total_charges / max(tenure, 1)],
                'login_frequency': [1 / last_login_days]
            })
            
            # Scale features
            numerical_cols = ['age', 'tenure', 'monthly_charges', 'total_charges', 
                             'support_calls', 'last_login_days', 'avg_support_calls_per_month',
                             'value_per_month', 'login_frequency']
            
            input_data[numerical_cols] = self.preprocessor.scaler.transform(input_data[numerical_cols])
            
            # Predict
            churn_prob = self.churn_predictor.predict_churn_probability(input_data)[0]
            
            # Display result
            st.subheader("Prediction Result")
            st.metric("Churn Probability", f"{churn_prob:.2%}")
            
            if churn_prob > 0.7:
                st.error("🚨 High churn risk! Consider retention strategies.")
            elif churn_prob > 0.4:
                st.warning("⚠️ Medium churn risk. Monitor closely.")
            else:
                st.success("✅ Low churn risk. Customer is likely to stay.")