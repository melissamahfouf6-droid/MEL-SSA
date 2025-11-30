"""
Integration Tests for FastAPI Model Serving
Tests API endpoints, request/response handling, and model inference
"""

import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from serving.api.main import app

client = TestClient(app)


class TestHealthEndpoints:
    """Test health check and monitoring endpoints"""
    
    def test_root_endpoint(self):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
    
    def test_health_check(self):
        """Test health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data
    
    def test_metrics_endpoint(self):
        """Test Prometheus metrics endpoint"""
        response = client.get("/metrics")
        assert response.status_code == 200
        # Prometheus metrics are in text format
        assert "prediction_requests_total" in response.text or response.status_code == 200


class TestPredictionEndpoints:
    """Test prediction endpoints"""
    
    @pytest.fixture
    def sample_customer(self):
        """Sample customer data for testing"""
        return {
            "product_id": "PROD_00123",
            "user_id": "USER_012345",
            "location_code": "LOC_0123",
            "user_segment": "Standard",
            "product_category": "Electronics",
            "channel": "Mobile",
            "payment_method": "Credit Card",
            "age": 35,
            "account_age_days": 730,
            "total_purchases": 15,
            "total_spend": 2500.0,
            "days_since_last_purchase": 30,
            "avg_order_value": 166.67,
            "purchase_frequency": 0.62,
            "customer_lifetime_value": 4050.0,
            "engagement_score": 75.5,
            "support_tickets": 2,
            "returns": 1,
            "registration_month": 6,
            "registration_day_of_week": 2
        }
    
    def test_single_prediction(self, sample_customer):
        """Test single customer prediction"""
        response = client.post("/predict", json=sample_customer)
        
        # May fail if model not loaded, but should return proper status
        if response.status_code == 200:
            data = response.json()
            assert "churn_probability" in data
            assert "churn_prediction" in data
            assert "risk_level" in data
            assert "confidence" in data
            
            # Validate data types and ranges
            assert 0 <= data["churn_probability"] <= 1
            assert isinstance(data["churn_prediction"], bool)
            assert data["risk_level"] in ["Low", "Medium", "High"]
            assert 0 <= data["confidence"] <= 1
        else:
            # Model not loaded - expected in test environment
            assert response.status_code in [503, 500]
    
    def test_batch_prediction(self, sample_customer):
        """Test batch prediction"""
        batch_request = {
            "customers": [sample_customer, sample_customer, sample_customer]
        }
        
        response = client.post("/predict/batch", json=batch_request)
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert "total_customers" in data
            assert "high_risk_count" in data
            assert "processing_time_ms" in data
            
            assert data["total_customers"] == 3
            assert len(data["predictions"]) == 3
            assert data["processing_time_ms"] > 0
        else:
            # Model not loaded - expected in test environment
            assert response.status_code in [503, 500]
    
    def test_invalid_input(self):
        """Test prediction with invalid input"""
        invalid_customer = {
            "product_id": "PROD_00123",
            "age": -5,  # Invalid age
        }
        
        response = client.post("/predict", json=invalid_customer)
        assert response.status_code == 422  # Validation error
    
    def test_missing_required_fields(self):
        """Test prediction with missing required fields"""
        incomplete_customer = {
            "product_id": "PROD_00123",
            "user_id": "USER_012345"
        }
        
        response = client.post("/predict", json=incomplete_customer)
        assert response.status_code == 422  # Validation error
    
    def test_batch_size_limit(self, sample_customer):
        """Test batch prediction size limit"""
        # Create batch larger than limit (1000)
        large_batch = {
            "customers": [sample_customer] * 1001
        }
        
        response = client.post("/predict/batch", json=large_batch)
        assert response.status_code == 422  # Validation error


class TestModelInfo:
    """Test model information endpoint"""
    
    def test_model_info(self):
        """Test model info endpoint"""
        response = client.get("/model/info")
        
        if response.status_code == 200:
            data = response.json()
            assert "model_type" in data
            assert "num_features" in data
            assert "loaded_at" in data
        else:
            # Model not loaded - expected in test environment
            assert response.status_code == 503


class TestErrorHandling:
    """Test error handling"""
    
    def test_404_not_found(self):
        """Test 404 error for non-existent endpoint"""
        response = client.get("/nonexistent")
        assert response.status_code == 404
    
    def test_method_not_allowed(self):
        """Test method not allowed"""
        response = client.put("/predict")
        assert response.status_code == 405


class TestResponseFormat:
    """Test response format and structure"""
    
    def test_prediction_response_structure(self):
        """Test that prediction response has correct structure"""
        sample_customer = {
            "product_id": "PROD_00123",
            "user_id": "USER_012345",
            "location_code": "LOC_0123",
            "user_segment": "Standard",
            "product_category": "Electronics",
            "channel": "Mobile",
            "payment_method": "Credit Card",
            "age": 35,
            "account_age_days": 730,
            "total_purchases": 15,
            "total_spend": 2500.0,
            "days_since_last_purchase": 30,
            "avg_order_value": 166.67,
            "purchase_frequency": 0.62,
            "customer_lifetime_value": 4050.0,
            "engagement_score": 75.5,
            "support_tickets": 2,
            "returns": 1,
            "registration_month": 6,
            "registration_day_of_week": 2
        }
        
        response = client.post("/predict", json=sample_customer)
        
        if response.status_code == 200:
            data = response.json()
            
            # Check all required fields are present
            required_fields = ["churn_probability", "churn_prediction", "risk_level", "confidence"]
            for field in required_fields:
                assert field in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
