import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

class SalesAnalyzer:
    def __init__(self, transactions_df, customers_df):
        self.transactions = transactions_df
        self.customers = customers_df
        self.transactions['date'] = pd.to_datetime(self.transactions['date'])
        
    def monthly_sales_trend(self):
        """Calculate monthly sales trend"""
        monthly_sales = self.transactions.groupby(
            self.transactions['date'].dt.to_period('M')
        )['amount'].sum()
        
        return monthly_sales
    
    def top_products(self, n=10):
        """Get top n products by sales"""
        product_sales = self.transactions.groupby('product_category')['amount'].agg(['sum', 'count']).round(2)
        product_sales.columns = ['total_revenue', 'transaction_count']
        return product_sales.sort_values('total_revenue', ascending=False).head(n)
    
    def customer_segmentation(self):
        """Segment customers based on RFM analysis"""
        # Recency: Days since last purchase
        max_date = self.transactions['date'].max()
        customer_recency = self.transactions.groupby('customer_id')['date'].max()
        customer_recency = (max_date - customer_recency).dt.days
        
        # Frequency: Number of purchases
        customer_frequency = self.transactions.groupby('customer_id').size()
        
        # Monetary: Total spending
        customer_monetary = self.transactions.groupby('customer_id')['amount'].sum()
        
        # Create RFM dataframe
        rfm_df = pd.DataFrame({
            'customer_id': customer_recency.index,
            'recency': customer_recency.values,
            'frequency': customer_frequency.values,
            'monetary': customer_monetary.values
        })
        
        # RFM scoring
        rfm_df['r_score'] = pd.qcut(rfm_df['recency'], 4, labels=[4, 3, 2, 1])
        rfm_df['f_score'] = pd.qcut(rfm_df['frequency'], 4, labels=[1, 2, 3, 4])
        rfm_df['m_score'] = pd.qcut(rfm_df['monetary'], 4, labels=[1, 2, 3, 4])
        
        rfm_df['rfm_score'] = rfm_df['r_score'].astype(str) + rfm_df['f_score'].astype(str) + rfm_df['m_score'].astype(str)
        
        # Segment customers
        segment_map = {
            r'111|112|121|131|141|151': 'Lost Customers',
            r'332|322|233|232|223|222|132|123|122|212|211': 'Hibernating Customers',
            r'311|411|331|421|341|321|412|311|421': 'At Risk',
            r'433|434|443|444|343|344|443|444': 'Loyal Customers',
            r'533|543|542|552|553|551': 'Champions'
        }
        
        rfm_df['segment'] = rfm_df['rfm_score']
        for pattern, segment in segment_map.items():
            rfm_df['segment'] = rfm_df['segment'].replace(to_replace=pattern, value=segment, regex=True)
        
        return rfm_df
    
    def churn_revenue_impact(self):
        """Analyze revenue impact of churn"""
        customer_revenue = self.transactions.groupby('customer_id')['amount'].sum().reset_index()
        churn_revenue = customer_revenue.merge(
            self.customers[['customer_id', 'churn']], 
            on='customer_id'
        )
        
        total_revenue_lost = churn_revenue[churn_revenue['churn'] == 1]['amount'].sum()
        churn_rate = self.customers['churn'].mean()
        
        return {
            'total_revenue_lost': total_revenue_lost,
            'churn_rate': churn_rate,
            'avg_revenue_per_churned_customer': total_revenue_lost / churn_revenue[churn_revenue['churn'] == 1].shape[0]
        }
    
    def generate_sales_report(self):
        """Generate comprehensive sales report"""
        report = {
            'monthly_sales': self.monthly_sales_trend(),
            'top_products': self.top_products(),
            'customer_segments': self.customer_segmentation(),
            'churn_impact': self.churn_revenue_impact(),
            'total_revenue': self.transactions['amount'].sum(),
            'avg_transaction_value': self.transactions['amount'].mean(),
            'total_customers': self.transactions['customer_id'].nunique()
        }
        
        return report