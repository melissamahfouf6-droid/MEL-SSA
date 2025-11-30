# MLOps Level 2: E-Commerce Customer Churn Prediction System

## 🎯 Project Overview

This project demonstrates **MLOps Level 2 maturity** (CI/CD Pipeline Automation) by implementing an end-to-end Machine Learning system for predicting customer churn in e-commerce, featuring high-cardinality categorical features.

### Business Problem
Predict customer churn to enable proactive retention strategies, reducing customer attrition and improving lifetime value.

### Key Features
- **High-Cardinality Handling**: Embeddings for product_id and user_id (10K+ unique values)
- **Hashed Features**: Location codes hashed into fixed buckets
- **Feature Crosses**: User segment × product category interactions
- **Automated CI/CD**: Full pipeline automation with testing and deployment
- **Experiment Tracking**: MLflow for versioning and model registry
- **Production Serving**: FastAPI-based REST API with Docker containerization
- **Monitoring**: Real-time model performance and data drift detection

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│   Data      │────▶│   Feature    │────▶│   Model     │────▶│   Model      │
│  Ingestion  │     │  Engineering │     │  Training   │     │  Registry    │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
       │                    │                    │                    │
       └────────────────────┴────────────────────┴────────────────────┘
                                    │
                            ┌───────▼────────┐
                            │    Prefect     │
                            │  Orchestrator  │
                            └───────┬────────┘
                                    │
       ┌────────────────────────────┴────────────────────────────┐
       │                                                          │
┌──────▼──────┐                                          ┌───────▼────────┐
│   Model     │                                          │   Monitoring   │
│   Serving   │                                          │   Dashboard    │
│  (FastAPI)  │                                          │  (Prometheus)  │
└─────────────┘                                          └────────────────┘
```

## 🛠️ Technology Stack

### Core MLOps Tools
- **Experiment Tracking**: MLflow (mandatory)
- **Orchestration**: Prefect (dynamic workflows)
- **Containerization**: Docker
- **CI/CD**: GitHub Actions
- **Testing**: pytest, unittest

### ML & Data Tools
- **ML Framework**: Scikit-learn, TensorFlow/Keras
- **Feature Engineering**: Custom embeddings, feature hashing
- **Data Processing**: Pandas, NumPy
- **Model Serving**: FastAPI, Uvicorn

### Monitoring & Quality
- **Monitoring**: Prometheus metrics, custom dashboards
- **Code Quality**: pylint, black, mypy
- **Testing**: pytest, coverage

## 📁 Project Structure

```
mlops-churn-prediction/
├── data/                      # Data storage
│   ├── raw/                   # Raw data
│   ├── processed/             # Processed data
│   └── features/              # Feature stores
├── models/                    # Model artifacts
│   ├── training/              # Training outputs
│   └── registry/              # Model registry
├── pipelines/                 # Pipeline components
│   ├── data_pipeline/         # Data processing
│   ├── training_pipeline/     # Model training
│   └── serving_pipeline/      # Inference pipeline
├── serving/                   # Model serving
│   ├── api/                   # FastAPI application
│   └── docker/                # Docker configurations
├── monitoring/                # Monitoring setup
│   ├── dashboards/            # Dashboard configs
│   └── metrics/               # Metrics collection
├── tests/                     # Test suites
│   ├── unit/                  # Unit tests
│   └── integration/           # Integration tests
├── ci_cd/                     # CI/CD configurations
│   ├── github_actions/        # GitHub Actions workflows
│   └── scripts/               # Deployment scripts
├── docs/                      # Documentation
│   ├── technical/             # Technical docs
│   ├── business/              # Business presentations
│   └── reports/               # Individual reports
├── notebooks/                 # Jupyter notebooks
└── config/                    # Configuration files
```

## 🚀 Quick Start

### Prerequisites
```bash
# Python 3.9+
python3 --version

# Install pip
curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python3 get-pip.py --user

# Docker (optional for local deployment)
docker --version
```

### Installation

1. **Clone and setup environment**
```bash
cd mlops-churn-prediction
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Initialize MLflow**
```bash
mlflow server --host 0.0.0.0 --port 5000 &
```

3. **Start Prefect server**
```bash
prefect server start &
```

4. **Generate synthetic data**
```bash
python pipelines/data_pipeline/generate_data.py
```

5. **Run training pipeline**
```bash
python pipelines/training_pipeline/train.py
```

6. **Start serving API**
```bash
cd serving/api
uvicorn main:app --host 0.0.0.0 --port 8000
```

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=pipelines --cov=serving tests/

# Run specific test suite
pytest tests/unit/
pytest tests/integration/
```

## 📊 ML Design Patterns Implemented

### 1. Embeddings Pattern
**Purpose**: Transform high-cardinality categorical features into dense, low-dimensional vectors.

**Implementation**:
- `product_id` (10,000+ unique values) → 32-dimensional embedding
- `user_id` (50,000+ unique values) → 64-dimensional embedding
- Learned via neural network training with gradient descent

**Benefits**:
- Captures semantic relationships between categories
- Reduces dimensionality while preserving information
- Enables transfer learning

### 2. Hashed Feature Pattern
**Purpose**: Convert categorical features into fixed-size buckets using hash functions.

**Implementation**:
- `location_code` → 1,000 buckets using MurmurHash3
- Accepts collision trade-off for memory efficiency

**Benefits**:
- Constant memory footprint
- Handles unseen categories gracefully
- Fast computation

### 3. Feature Cross Pattern
**Purpose**: Create interaction features to capture non-linear relationships.

**Implementation**:
- `user_segment × product_category` → composite feature
- `age_bucket × purchase_frequency` → behavioral patterns

**Benefits**:
- Model learns relationships faster
- Captures complex interactions
- Improves prediction accuracy

## 🔄 CI/CD Pipeline

### Commit Stage
1. Code checkout
2. Dependency installation
3. Linting (pylint, black)
4. Type checking (mypy)
5. Unit tests
6. Code coverage report

### Acceptance Test Stage
1. Integration tests
2. Model performance validation
3. API endpoint tests
4. Docker image build
5. Security scanning

### Deployment Stage
1. Model registration in MLflow
2. Container deployment
3. Smoke tests
4. Monitoring setup

## 📈 Monitoring & Observability

### Metrics Tracked
- **Model Performance**: Accuracy, Precision, Recall, F1-Score, AUC-ROC
- **Data Quality**: Missing values, outliers, distribution shifts
- **System Metrics**: Latency, throughput, error rates
- **Business Metrics**: Prediction volume, churn rate trends

### Alerts
- Model accuracy drops below threshold
- Data drift detected
- API latency exceeds SLA
- Error rate spike

## 👥 Team Roles (5-7 Members)

1. **Data Engineer**: Data pipeline, feature engineering, data validation
2. **ML Engineer**: Model development, training pipeline, experiment tracking
3. **MLOps Engineer**: Orchestration, CI/CD, infrastructure
4. **DevOps Engineer**: Containerization, deployment, monitoring
5. **QA Engineer**: Testing strategy, test automation
6. **Product Owner**: Requirements, business presentation, stakeholder communication
7. **Tech Lead**: Architecture, code review, technical documentation

## 📝 Deliverables

### 1. Working Demo
- Live prediction service
- Automated pipeline execution
- Monitoring dashboard

### 2. Individual Reports
- Personal contribution summary
- Technical implementation details
- Lessons learned

### 3. Business Presentation (PPT)
- Executive summary
- Business value proposition
- ROI analysis
- Risk mitigation strategies
- Operational efficiency gains

### 4. Video Presentation (5 minutes)
- System overview
- Live demo
- Key achievements
- Future roadmap

## 🎓 MLOps Level 2 Maturity Checklist

- [x] Automated data validation
- [x] Feature engineering pipeline
- [x] Experiment tracking (MLflow)
- [x] Model versioning and registry
- [x] Automated training pipeline
- [x] CI/CD automation
- [x] Automated testing (unit, integration)
- [x] Containerized deployment
- [x] Model serving API
- [x] Monitoring and alerting
- [x] Pipeline orchestration (Prefect)
- [x] Code quality checks
- [x] Documentation

## 📚 Documentation

- [Technical Architecture](docs/technical/architecture.md)
- [API Documentation](docs/technical/api_docs.md)
- [Deployment Guide](docs/technical/deployment.md)
- [Business Presentation](docs/business/presentation.pptx)
- [Individual Report Template](docs/reports/individual_report_template.md)

## 🔗 Useful Links

- MLflow UI: http://localhost:5000
- Prefect UI: http://localhost:4200
- API Documentation: http://localhost:8000/docs
- Monitoring Dashboard: http://localhost:3000

## 📄 License

This project is for educational purposes as part of the MLOps Term Project.

## 🤝 Contributing

Each team member should:
1. Create a feature branch
2. Implement assigned components
3. Write tests
4. Submit pull request
5. Document contributions in individual report

## 📞 Support

For questions or issues, please contact your team lead or refer to the project documentation.

---

**Note**: This project demonstrates MLOps Level 2 maturity with full CI/CD automation, suitable for production deployment in enterprise environments.
