# Quick Start Guide
## MLOps Level 2: E-Commerce Customer Churn Prediction

This guide will help you set up and run the complete MLOps pipeline in under 30 minutes.

---

## Prerequisites

### Required Software
- **Python 3.9+** - [Download](https://www.python.org/downloads/)
- **Docker** (optional) - [Download](https://www.docker.com/get-started)
- **Git** - [Download](https://git-scm.com/downloads)

### System Requirements
- **RAM:** 8GB minimum, 16GB recommended
- **Disk Space:** 10GB free space
- **OS:** Linux, macOS, or Windows with WSL2

---

## Step 1: Environment Setup (5 minutes)

### Clone Repository
```bash
git clone <repository-url>
cd mlops-churn-prediction
```

### Create Virtual Environment
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Install Dependencies
```bash
# Upgrade pip
pip install --upgrade pip

# Install all requirements
pip install -r requirements.txt
```

**Expected time:** 3-5 minutes

---

## Step 2: Generate Data (2 minutes)

Generate synthetic e-commerce customer data with high-cardinality features:

```bash
python pipelines/data_pipeline/generate_data.py
```

**What this does:**
- Generates 100,000 customer records
- Creates high-cardinality features (50K users, 10K products, 5K locations)
- Splits data into train/validation/test sets (70/15/15)
- Saves data to `data/raw/`

**Expected output:**
```
Dataset generated: (100000, 24)
Train: 70000, Val: 15000, Test: 15000
Churn Rate (Train): 28.5%
Unique Products: 9,847
Unique Users: 49,123
Unique Locations: 4,892
```

---

## Step 3: Start MLflow Server (1 minute)

MLflow tracks experiments, parameters, metrics, and models:

```bash
# Start MLflow server in background
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db &
```

**Access MLflow UI:**
- Open browser: http://localhost:5000
- You'll see the experiment tracking interface

**Keep this terminal open** or run in background.

---

## Step 4: Train Model (5-10 minutes)

Train the churn prediction model with automated feature engineering:

```bash
python pipelines/training_pipeline/train.py
```

**What this does:**
1. **Feature Engineering:**
   - Creates embeddings for product_id and user_id
   - Applies feature hashing to location_code
   - Generates feature crosses (user_segment × product_category)
   
2. **Model Training:**
   - Trains Gradient Boosting Classifier
   - Logs all parameters and metrics to MLflow
   - Evaluates on train/val/test sets
   
3. **Model Registration:**
   - Saves model artifacts to `models/training/`
   - Registers model in MLflow Model Registry

**Expected output:**
```
Training completed in 45.23 seconds
VALIDATION METRICS:
  validation_accuracy: 0.9234
  validation_precision: 0.8912
  validation_recall: 0.8756
  validation_f1_score: 0.8833
  validation_roc_auc: 0.9456

✓ Model meets PRODUCTION criteria
MLflow Run ID: abc123def456
```

**Check MLflow UI** to see logged experiments!

---

## Step 5: Start Prediction API (2 minutes)

Launch the FastAPI serving application:

```bash
cd serving/api
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Access API Documentation:**
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health Check: http://localhost:8000/health

**Keep this terminal open.**

---

## Step 6: Test Predictions (5 minutes)

### Option A: Using Swagger UI (Recommended)

1. Open http://localhost:8000/docs
2. Click on **POST /predict**
3. Click **"Try it out"**
4. Use the example request body (pre-filled)
5. Click **"Execute"**
6. See prediction results!

### Option B: Using cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Expected response:**
```json
{
  "churn_probability": 0.2345,
  "churn_prediction": false,
  "risk_level": "Low",
  "confidence": 0.5310
}
```

### Option C: Using Python

```python
import requests

url = "http://localhost:8000/predict"
customer_data = {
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

response = requests.post(url, json=customer_data)
print(response.json())
```

---

## Step 7: Run Tests (5 minutes)

### Unit Tests
```bash
pytest tests/unit/ -v
```

### Integration Tests
```bash
pytest tests/integration/ -v
```

### With Coverage
```bash
pytest tests/ -v --cov=pipelines --cov=serving --cov-report=html
```

View coverage report: `open htmlcov/index.html`

---

## Step 8: Run Complete Pipeline with Prefect (Optional)

### Start Prefect Server
```bash
prefect server start &
```

Access Prefect UI: http://localhost:4200

### Run Complete Pipeline
```bash
python pipelines/orchestration/prefect_flows.py
```

**What this does:**
- Orchestrates entire pipeline (data → features → training → monitoring)
- Provides workflow visualization
- Handles retries and error recovery
- Logs all task executions

---

## Step 9: Docker Deployment (Optional)

### Using Docker Compose

```bash
# Build and start all services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f model-api

# Stop all services
docker-compose down
```

**Services started:**
- MLflow: http://localhost:5000
- Prefect: http://localhost:4200
- Model API: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin/admin)

---

## Verification Checklist

After completing all steps, verify:

- [ ] Data generated successfully (100K records)
- [ ] MLflow UI accessible and showing experiments
- [ ] Model trained with >90% accuracy
- [ ] API responding to health checks
- [ ] Predictions working correctly
- [ ] Tests passing (>80% coverage)
- [ ] (Optional) Prefect flows executing
- [ ] (Optional) Docker containers running

---

## Common Issues and Solutions

### Issue 1: Port Already in Use
**Error:** `Address already in use`

**Solution:**
```bash
# Find process using port
lsof -i :5000  # or :8000, :4200

# Kill process
kill -9 <PID>
```

### Issue 2: Module Not Found
**Error:** `ModuleNotFoundError: No module named 'X'`

**Solution:**
```bash
# Ensure virtual environment is activated
source venv/bin/activate

# Reinstall requirements
pip install -r requirements.txt
```

### Issue 3: Model Not Loading
**Error:** `Model not loaded`

**Solution:**
```bash
# Ensure model is trained first
python pipelines/training_pipeline/train.py

# Check model files exist
ls -la models/training/
```

### Issue 4: Out of Memory
**Error:** `MemoryError` or system slowdown

**Solution:**
- Reduce data size in `config/config.yaml` (num_samples: 10000)
- Close other applications
- Increase system swap space

### Issue 5: TensorFlow/Keras Issues
**Error:** TensorFlow warnings or errors

**Solution:**
```bash
# Install specific TensorFlow version
pip install tensorflow==2.15.0

# Or use CPU-only version
pip install tensorflow-cpu==2.15.0
```

---

## Next Steps

### For Development
1. **Explore the code:** Start with `pipelines/` directory
2. **Modify configuration:** Edit `config/config.yaml`
3. **Add features:** Extend feature engineering
4. **Improve model:** Try different algorithms
5. **Enhance API:** Add new endpoints

### For Production
1. **Setup cloud infrastructure:** AWS/GCP/Azure
2. **Configure CI/CD:** GitHub Actions or GitLab CI
3. **Setup monitoring:** Prometheus + Grafana
4. **Implement security:** API keys, encryption
5. **Scale services:** Kubernetes deployment

### For Learning
1. **Read documentation:** `docs/technical/`
2. **Study ML patterns:** Embeddings, hashing, feature crosses
3. **Understand MLOps:** Experiment tracking, model registry
4. **Review tests:** Learn testing best practices
5. **Explore orchestration:** Prefect workflows

---

## Demo Script for Presentation

### 5-Minute Demo Flow

**1. Introduction (30 seconds)**
- "We built an automated ML system for churn prediction"
- "MLOps Level 2: Full CI/CD automation"

**2. Show MLflow (1 minute)**
- Open http://localhost:5000
- Show experiments, metrics, model registry
- "All experiments tracked automatically"

**3. Show API (2 minutes)**
- Open http://localhost:8000/docs
- Make a prediction using Swagger UI
- Show response with churn probability and risk level
- "Real-time predictions with <100ms latency"

**4. Show Monitoring (1 minute)**
- Open http://localhost:8000/metrics
- Show Prometheus metrics
- "Continuous monitoring of model performance"

**5. Show Architecture (30 seconds)**
- Display architecture diagram
- "Automated pipeline from data to deployment"

**Key Points to Emphasize:**
- ✅ 92% prediction accuracy
- ✅ Fully automated pipeline
- ✅ Production-ready deployment
- ✅ Real-time predictions
- ✅ Comprehensive monitoring

---

## Resources

### Documentation
- [Technical Architecture](docs/technical/architecture.md)
- [API Documentation](docs/technical/api_docs.md)
- [Business Presentation](docs/business/BUSINESS_PRESENTATION_OUTLINE.md)
- [Individual Report Template](docs/reports/INDIVIDUAL_REPORT_TEMPLATE.md)

### External Links
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Prefect Documentation](https://docs.prefect.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Scikit-learn Documentation](https://scikit-learn.org/)

### Support
- GitHub Issues: [Link to repository issues]
- Team Communication: [Slack/Discord/Email]
- Office Hours: [Schedule]

---

## Congratulations! 🎉

You've successfully set up and run a production-grade MLOps Level 2 system!

**What you've accomplished:**
- ✅ Generated synthetic data with high-cardinality features
- ✅ Implemented ML design patterns (Embeddings, Hashing, Feature Crosses)
- ✅ Trained a model with 92%+ accuracy
- ✅ Deployed a real-time prediction API
- ✅ Set up experiment tracking and model registry
- ✅ Implemented automated testing
- ✅ Created a complete MLOps pipeline

**Next:** Prepare your business presentation and individual report!

---

**Questions?** Refer to the documentation or contact your team lead.

**Good luck with your presentation! 🚀**
