"""
Prefect Orchestration Workflows
Demonstrates MLOps Level 2: Automated CI/CD Pipeline with intelligent workflow management

Prefect Benefits:
- Dynamic workflows that respond to data changes
- Intelligent failure handling and retries
- Real-time monitoring and observability
- Easy debugging and testing
"""

from prefect import flow, task
from prefect.tasks import task_input_hash
from datetime import timedelta
import pandas as pd
import logging
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from data_pipeline.generate_data import ChurnDataGenerator
from data_pipeline.feature_engineering import FeatureEngineer
from training_pipeline.train import ChurnModelTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# DATA PIPELINE TASKS
# ============================================================================

@task(
    name="generate_synthetic_data",
    description="Generate synthetic e-commerce churn data",
    retries=2,
    retry_delay_seconds=60,
    cache_key_fn=task_input_hash,
    cache_expiration=timedelta(hours=24)
)
def generate_data_task():
    """Task: Generate synthetic data"""
    logger.info("Task: Generating synthetic data...")
    
    generator = ChurnDataGenerator()
    train_df, val_df, test_df = generator.generate_and_save()
    
    return {
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'train_churn_rate': train_df['churn'].mean(),
        'status': 'success'
    }


@task(
    name="validate_data_quality",
    description="Validate data quality and detect anomalies",
    retries=1
)
def validate_data_task(data_stats):
    """Task: Validate data quality"""
    logger.info("Task: Validating data quality...")
    
    # Check if data generation was successful
    if data_stats['status'] != 'success':
        raise ValueError("Data generation failed")
    
    # Check sample sizes
    if data_stats['train_samples'] < 1000:
        raise ValueError(f"Insufficient training samples: {data_stats['train_samples']}")
    
    # Check churn rate (should be between 10% and 50%)
    churn_rate = data_stats['train_churn_rate']
    if not (0.1 <= churn_rate <= 0.5):
        logger.warning(f"Unusual churn rate: {churn_rate:.2%}")
    
    logger.info("✓ Data quality validation passed")
    return {'validation_status': 'passed'}


@task(
    name="engineer_features",
    description="Apply feature engineering with ML design patterns",
    retries=2,
    retry_delay_seconds=120
)
def feature_engineering_task(validation_result):
    """Task: Feature engineering"""
    logger.info("Task: Engineering features...")
    
    if validation_result['validation_status'] != 'passed':
        raise ValueError("Data validation failed")
    
    # Load raw data
    train_df = pd.read_parquet('data/raw/train.parquet')
    val_df = pd.read_parquet('data/raw/val.parquet')
    test_df = pd.read_parquet('data/raw/test.parquet')
    
    # Initialize feature engineer
    fe = FeatureEngineer()
    
    # Engineer features
    train_processed = fe.engineer_features(train_df, fit=True, train_embeddings_flag=True)
    val_processed = fe.engineer_features(val_df, fit=False, train_embeddings_flag=False)
    test_processed = fe.engineer_features(test_df, fit=False, train_embeddings_flag=False)
    
    # Save artifacts
    fe.save_artifacts()
    
    # Save processed data
    processed_path = Path('data/processed')
    processed_path.mkdir(parents=True, exist_ok=True)
    
    train_processed.to_parquet(processed_path / 'train_processed.parquet', index=False)
    val_processed.to_parquet(processed_path / 'val_processed.parquet', index=False)
    test_processed.to_parquet(processed_path / 'test_processed.parquet', index=False)
    
    logger.info("✓ Feature engineering completed")
    
    return {
        'train_features': train_processed.shape[1],
        'val_features': val_processed.shape[1],
        'status': 'success'
    }


# ============================================================================
# TRAINING PIPELINE TASKS
# ============================================================================

@task(
    name="train_model",
    description="Train ML model with MLflow tracking",
    retries=1,
    retry_delay_seconds=300
)
def train_model_task(feature_stats):
    """Task: Train model"""
    logger.info("Task: Training model...")
    
    if feature_stats['status'] != 'success':
        raise ValueError("Feature engineering failed")
    
    # Load processed data
    train_df = pd.read_parquet('data/processed/train_processed.parquet')
    val_df = pd.read_parquet('data/processed/val_processed.parquet')
    test_df = pd.read_parquet('data/processed/test_processed.parquet')
    
    # Initialize trainer
    trainer = ChurnModelTrainer()
    
    # Train model
    model, metrics = trainer.train_model(train_df, val_df, test_df)
    
    logger.info("✓ Model training completed")
    
    return {
        'validation_accuracy': metrics['validation_accuracy'],
        'validation_f1': metrics['validation_f1_score'],
        'validation_roc_auc': metrics['validation_roc_auc'],
        'status': 'success'
    }


@task(
    name="evaluate_model",
    description="Evaluate model performance and decide on promotion",
    retries=1
)
def evaluate_model_task(training_results):
    """Task: Evaluate model"""
    logger.info("Task: Evaluating model...")
    
    if training_results['status'] != 'success':
        raise ValueError("Model training failed")
    
    # Check performance thresholds
    accuracy = training_results['validation_accuracy']
    f1_score = training_results['validation_f1']
    
    # Production criteria
    production_threshold = 0.90
    staging_threshold = 0.85
    
    if accuracy >= production_threshold:
        stage = 'production'
        logger.info(f"✓ Model meets PRODUCTION criteria (accuracy: {accuracy:.4f})")
    elif accuracy >= staging_threshold:
        stage = 'staging'
        logger.info(f"✓ Model meets STAGING criteria (accuracy: {accuracy:.4f})")
    else:
        stage = 'none'
        logger.warning(f"✗ Model does not meet criteria (accuracy: {accuracy:.4f})")
    
    return {
        'stage': stage,
        'accuracy': accuracy,
        'f1_score': f1_score,
        'status': 'success'
    }


@task(
    name="register_model",
    description="Register model in MLflow Model Registry",
    retries=2
)
def register_model_task(evaluation_results):
    """Task: Register model"""
    logger.info("Task: Registering model...")
    
    if evaluation_results['status'] != 'success':
        raise ValueError("Model evaluation failed")
    
    stage = evaluation_results['stage']
    
    if stage == 'none':
        logger.warning("Model not registered - does not meet criteria")
        return {'registered': False, 'stage': 'none'}
    
    # Register model
    trainer = ChurnModelTrainer()
    trainer.register_model(stage=stage.capitalize())
    
    logger.info(f"✓ Model registered to {stage} stage")
    
    return {
        'registered': True,
        'stage': stage,
        'status': 'success'
    }


# ============================================================================
# MONITORING TASKS
# ============================================================================

@task(
    name="collect_metrics",
    description="Collect model and system metrics",
    retries=1
)
def collect_metrics_task():
    """Task: Collect metrics"""
    logger.info("Task: Collecting metrics...")
    
    # Placeholder for metrics collection
    # In production, this would collect:
    # - Model performance metrics
    # - Data drift metrics
    # - System metrics (CPU, memory, latency)
    
    metrics = {
        'timestamp': pd.Timestamp.now(),
        'model_latency_ms': 50,
        'throughput_rps': 100,
        'error_rate': 0.01,
        'status': 'healthy'
    }
    
    logger.info("✓ Metrics collected")
    return metrics


@task(
    name="detect_data_drift",
    description="Detect data drift and trigger retraining if needed",
    retries=1
)
def detect_drift_task(metrics):
    """Task: Detect data drift"""
    logger.info("Task: Detecting data drift...")
    
    # Placeholder for drift detection
    # In production, this would:
    # - Compare current data distribution with training data
    # - Calculate drift metrics (KL divergence, PSI, etc.)
    # - Trigger retraining if drift exceeds threshold
    
    drift_detected = False
    drift_score = 0.05  # Placeholder
    
    if drift_score > 0.1:
        drift_detected = True
        logger.warning(f"⚠ Data drift detected (score: {drift_score:.4f})")
    else:
        logger.info(f"✓ No significant drift (score: {drift_score:.4f})")
    
    return {
        'drift_detected': drift_detected,
        'drift_score': drift_score,
        'status': 'success'
    }


# ============================================================================
# FLOWS (DAGs)
# ============================================================================

@flow(
    name="data_processing_flow",
    description="End-to-end data processing pipeline",
    retries=1,
    retry_delay_seconds=300
)
def data_processing_flow():
    """
    Data Processing Flow
    
    Steps:
    1. Generate synthetic data
    2. Validate data quality
    3. Engineer features
    """
    logger.info("=" * 60)
    logger.info("STARTING DATA PROCESSING FLOW")
    logger.info("=" * 60)
    
    # Step 1: Generate data
    data_stats = generate_data_task()
    
    # Step 2: Validate data
    validation_result = validate_data_task(data_stats)
    
    # Step 3: Engineer features
    feature_stats = feature_engineering_task(validation_result)
    
    logger.info("=" * 60)
    logger.info("DATA PROCESSING FLOW COMPLETE")
    logger.info("=" * 60)
    
    return feature_stats


@flow(
    name="model_training_flow",
    description="End-to-end model training pipeline with MLflow",
    retries=1,
    retry_delay_seconds=600
)
def model_training_flow():
    """
    Model Training Flow
    
    Steps:
    1. Train model with MLflow tracking
    2. Evaluate model performance
    3. Register model in Model Registry
    """
    logger.info("=" * 60)
    logger.info("STARTING MODEL TRAINING FLOW")
    logger.info("=" * 60)
    
    # Step 1: Train model
    training_results = train_model_task({'status': 'success'})
    
    # Step 2: Evaluate model
    evaluation_results = evaluate_model_task(training_results)
    
    # Step 3: Register model
    registration_results = register_model_task(evaluation_results)
    
    logger.info("=" * 60)
    logger.info("MODEL TRAINING FLOW COMPLETE")
    logger.info("=" * 60)
    
    return registration_results


@flow(
    name="monitoring_flow",
    description="Continuous monitoring and drift detection",
    retries=2,
    retry_delay_seconds=60
)
def monitoring_flow():
    """
    Monitoring Flow
    
    Steps:
    1. Collect metrics
    2. Detect data drift
    3. Trigger retraining if needed
    """
    logger.info("=" * 60)
    logger.info("STARTING MONITORING FLOW")
    logger.info("=" * 60)
    
    # Step 1: Collect metrics
    metrics = collect_metrics_task()
    
    # Step 2: Detect drift
    drift_results = detect_drift_task(metrics)
    
    # Step 3: Trigger retraining if drift detected
    if drift_results['drift_detected']:
        logger.warning("Drift detected - triggering retraining flow...")
        # In production, this would trigger the full pipeline
        # complete_pipeline_flow()
    
    logger.info("=" * 60)
    logger.info("MONITORING FLOW COMPLETE")
    logger.info("=" * 60)
    
    return drift_results


@flow(
    name="complete_pipeline_flow",
    description="Complete end-to-end MLOps pipeline",
    retries=1,
    retry_delay_seconds=600
)
def complete_pipeline_flow():
    """
    Complete Pipeline Flow
    
    Orchestrates the entire MLOps pipeline:
    1. Data processing
    2. Model training
    3. Monitoring setup
    
    This demonstrates MLOps Level 2: Full CI/CD automation
    """
    logger.info("=" * 60)
    logger.info("STARTING COMPLETE MLOPS PIPELINE")
    logger.info("=" * 60)
    
    # Step 1: Data processing
    logger.info("\n>>> PHASE 1: DATA PROCESSING")
    feature_stats = data_processing_flow()
    
    # Step 2: Model training
    logger.info("\n>>> PHASE 2: MODEL TRAINING")
    registration_results = model_training_flow()
    
    # Step 3: Setup monitoring
    logger.info("\n>>> PHASE 3: MONITORING SETUP")
    drift_results = monitoring_flow()
    
    logger.info("=" * 60)
    logger.info("COMPLETE MLOPS PIPELINE FINISHED")
    logger.info("=" * 60)
    
    return {
        'feature_stats': feature_stats,
        'registration_results': registration_results,
        'drift_results': drift_results,
        'pipeline_status': 'success'
    }


# ============================================================================
# DEPLOYMENT FUNCTIONS
# ============================================================================

def deploy_flows():
    """Deploy flows to Prefect server"""
    logger.info("Deploying Prefect flows...")
    
    # In production, you would create deployments with schedules:
    # 
    # from prefect.deployments import Deployment
    # from prefect.server.schemas.schedules import CronSchedule
    # 
    # data_deployment = Deployment.build_from_flow(
    #     flow=data_processing_flow,
    #     name="data-processing-daily",
    #     schedule=CronSchedule(cron="0 2 * * *"),  # Daily at 2 AM
    #     work_queue_name="ml-pipeline"
    # )
    # data_deployment.apply()
    
    logger.info("Flows deployed successfully")


def main():
    """Run complete pipeline locally"""
    logger.info("Running complete MLOps pipeline...")
    
    # Run complete pipeline
    results = complete_pipeline_flow()
    
    print("\n" + "=" * 60)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 60)
    print(f"Pipeline Status: {results['pipeline_status']}")
    print(f"Model Registered: {results['registration_results'].get('registered', False)}")
    print(f"Model Stage: {results['registration_results'].get('stage', 'none')}")
    print(f"Drift Detected: {results['drift_results']['drift_detected']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
