"""
Unit Tests for Feature Engineering
Tests ML design patterns: Embeddings, Hashed Features, Feature Crosses
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from pipelines.data_pipeline.feature_engineering import FeatureEngineer


@pytest.fixture
def sample_data():
    """Create sample data for testing"""
    return pd.DataFrame({
        'product_id': ['PROD_00001', 'PROD_00002', 'PROD_00003'],
        'user_id': ['USER_000001', 'USER_000002', 'USER_000003'],
        'location_code': ['LOC_0001', 'LOC_0002', 'LOC_0003'],
        'user_segment': ['Premium', 'Standard', 'Basic'],
        'product_category': ['Electronics', 'Fashion', 'Home'],
        'channel': ['Web', 'Mobile', 'App'],
        'payment_method': ['Credit Card', 'Debit Card', 'PayPal'],
        'age': [35, 28, 42],
        'account_age_days': [730, 365, 1095],
        'total_purchases': [15, 8, 25],
        'total_spend': [2500.0, 800.0, 5000.0],
        'days_since_last_purchase': [30, 60, 15],
        'avg_order_value': [166.67, 100.0, 200.0],
        'purchase_frequency': [0.62, 0.66, 0.68],
        'customer_lifetime_value': [4050.0, 1328.0, 8400.0],
        'engagement_score': [75.5, 45.2, 88.3],
        'support_tickets': [2, 5, 1],
        'returns': [1, 3, 0],
        'registration_month': [6, 3, 9],
        'registration_day_of_week': [2, 4, 1],
        'churn': [0, 1, 0]
    })


@pytest.fixture
def feature_engineer():
    """Create FeatureEngineer instance"""
    return FeatureEngineer()


class TestFeatureCross:
    """Test Feature Cross pattern"""
    
    def test_feature_cross_creation(self, feature_engineer, sample_data):
        """Test that feature crosses are created correctly"""
        df = feature_engineer.create_feature_crosses(sample_data)
        
        # Check that new columns are created
        assert 'user_segment_X_product_category' in df.columns
        assert 'age_X_purchase_freq' in df.columns
        assert 'channel_X_payment' in df.columns
        
        # Check format
        assert df['user_segment_X_product_category'].iloc[0] == 'Premium_X_Electronics'
        assert df['channel_X_payment'].iloc[0] == 'Web_X_Credit Card'
    
    def test_age_bucketing(self, feature_engineer, sample_data):
        """Test age bucketing for feature cross"""
        df = feature_engineer.create_feature_crosses(sample_data)
        
        assert 'age_bucket' in df.columns
        assert df['age_bucket'].dtype.name == 'category'
    
    def test_purchase_frequency_bucketing(self, feature_engineer, sample_data):
        """Test purchase frequency bucketing"""
        df = feature_engineer.create_feature_crosses(sample_data)
        
        assert 'purchase_freq_bucket' in df.columns
        assert df['purchase_freq_bucket'].dtype.name == 'category'


class TestHashedFeature:
    """Test Hashed Feature pattern"""
    
    def test_feature_hashing(self, feature_engineer, sample_data):
        """Test that feature hashing works correctly"""
        n_buckets = 100
        df = feature_engineer.apply_feature_hashing(sample_data, 'location_code', n_buckets)
        
        # Check that hashed column is created
        assert 'location_code_hashed' in df.columns
        
        # Check that values are within bucket range
        assert df['location_code_hashed'].min() >= 0
        assert df['location_code_hashed'].max() < n_buckets
    
    def test_hash_consistency(self, feature_engineer, sample_data):
        """Test that same values hash to same buckets"""
        n_buckets = 100
        df1 = feature_engineer.apply_feature_hashing(sample_data, 'location_code', n_buckets)
        df2 = feature_engineer.apply_feature_hashing(sample_data, 'location_code', n_buckets)
        
        # Same input should produce same hash
        assert (df1['location_code_hashed'] == df2['location_code_hashed']).all()
    
    def test_hash_collision_handling(self, feature_engineer):
        """Test that hash collisions are handled (multiple values can map to same bucket)"""
        # Create data with many unique values
        data = pd.DataFrame({
            'location_code': [f'LOC_{i:04d}' for i in range(1000)]
        })
        
        n_buckets = 100
        df = feature_engineer.apply_feature_hashing(data, 'location_code', n_buckets)
        
        # With 1000 values and 100 buckets, we expect collisions
        unique_hashes = df['location_code_hashed'].nunique()
        assert unique_hashes <= n_buckets
        assert unique_hashes < 1000  # Collisions occurred


class TestEmbeddings:
    """Test Embeddings pattern"""
    
    def test_label_encoding(self, feature_engineer, sample_data):
        """Test label encoding for embeddings"""
        encoded = feature_engineer.prepare_embedding_data(sample_data, 'product_id')
        
        assert len(encoded) == len(sample_data)
        assert encoded.min() >= 0
        assert encoded.max() < sample_data['product_id'].nunique()
    
    def test_embedding_model_creation(self, feature_engineer):
        """Test embedding model creation"""
        vocab_size = 100
        embedding_dim = 32
        
        model = feature_engineer.create_embedding_model(vocab_size, embedding_dim, 'test_column')
        
        assert model is not None
        assert len(model.layers) > 0
        
        # Check embedding layer
        embedding_layer = model.layers[0]
        assert embedding_layer.output_dim == embedding_dim


class TestCategoricalEncoding:
    """Test categorical feature encoding"""
    
    def test_categorical_encoding(self, feature_engineer, sample_data):
        """Test that categorical features are encoded"""
        df = feature_engineer.create_feature_crosses(sample_data)
        df = feature_engineer.encode_categorical_features(df, fit=True)
        
        # Check that encoded columns are created
        assert 'user_segment_encoded' in df.columns
        assert 'product_category_encoded' in df.columns
        assert 'channel_encoded' in df.columns
    
    def test_encoding_consistency(self, feature_engineer, sample_data):
        """Test that encoding is consistent"""
        df = feature_engineer.create_feature_crosses(sample_data)
        df1 = feature_engineer.encode_categorical_features(df, fit=True)
        df2 = feature_engineer.encode_categorical_features(df, fit=False)
        
        # Same input should produce same encoding
        assert (df1['user_segment_encoded'] == df2['user_segment_encoded']).all()


class TestNumericalScaling:
    """Test numerical feature scaling"""
    
    def test_numerical_scaling(self, feature_engineer, sample_data):
        """Test that numerical features are scaled"""
        df = feature_engineer.scale_numerical_features(sample_data, fit=True)
        
        # Check that scaled columns are created
        assert 'age_scaled' in df.columns
        assert 'total_purchases_scaled' in df.columns
        assert 'total_spend_scaled' in df.columns
    
    def test_scaling_range(self, feature_engineer, sample_data):
        """Test that scaled values are in reasonable range"""
        df = feature_engineer.scale_numerical_features(sample_data, fit=True)
        
        # StandardScaler should produce values roughly in [-3, 3] range
        assert df['age_scaled'].abs().max() < 5
        assert df['total_spend_scaled'].abs().max() < 5


class TestEndToEndPipeline:
    """Test complete feature engineering pipeline"""
    
    def test_pipeline_execution(self, feature_engineer, sample_data):
        """Test that complete pipeline runs without errors"""
        # Note: This test doesn't train embeddings to save time
        df = feature_engineer.engineer_features(
            sample_data, 
            fit=True, 
            train_embeddings_flag=False
        )
        
        assert df is not None
        assert len(df) == len(sample_data)
        assert df.shape[1] > sample_data.shape[1]  # New features created
    
    def test_pipeline_preserves_target(self, feature_engineer, sample_data):
        """Test that target variable is preserved"""
        df = feature_engineer.engineer_features(
            sample_data, 
            fit=True, 
            train_embeddings_flag=False
        )
        
        assert 'churn' in df.columns
        assert (df['churn'] == sample_data['churn']).all()
    
    def test_pipeline_creates_expected_features(self, feature_engineer, sample_data):
        """Test that expected features are created"""
        df = feature_engineer.engineer_features(
            sample_data, 
            fit=True, 
            train_embeddings_flag=False
        )
        
        # Feature crosses
        assert 'user_segment_X_product_category' in df.columns
        
        # Hashed features
        assert 'location_code_hashed' in df.columns
        
        # Encoded features
        assert 'user_segment_encoded' in df.columns
        
        # Scaled features
        assert 'age_scaled' in df.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
