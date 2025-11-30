"""
Model Training Pipeline with MLflow Experiment Tracking
Demonstrates MLOps Level 2: Automated training with full experiment tracking
"""

import numpy as np
import pandas as pd
import yaml
import logging
import mlflow
import mlflow.sklearn
import mlflow.keras
from pathlib import Path
from datetime import datetime

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix, classification_report
)
import joblib

# Add parent directory to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from data_pipeline.feature_engineering import FeatureEngineer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChurnModelTrainer:
    """Model training with MLflow experiment tracking"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize trainer"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_config = self.config['model']
        self.mlflow_config = self.config['mlflow']
        
        # Setup MLflow
        mlflow.set_tracking_uri(self.mlflow_config['tracking_uri'])
        mlflow.set_experiment(self.mlflow_config['experiment_name'])
        
        self.model = None
        self.feature_engineer = FeatureEngineer(config_path)
        
        logger.info("ChurnModelTrainer initialized")
    
    def prepare_features(self, df):
        """Prepare features for training"""
        # Select feature columns (exclude target and metadata)
        exclude_cols = [
            'churn', 'data_version', 'generated_at', 'registration_date', 
            'last_purchase_date', 'product_id', 'user_id', 'location_code',
            'user_segment', 'product_category', 'channel', 'payment_method',
            'age_bucket', 'purchase_freq_bucket', 'user_segment_X_product_category',
            'age_X_purchase_freq', 'channel_X_payment'
        ]
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols]
        y = df['churn'] if 'churn' in df.columns else None
        
        return X, y, feature_cols
    
    def create_model(self, model_type=None):
        """Create model based on configuration"""
        if model_type is None:
            model_type = self.model_config['type']
        
        logger.info(f"Creating {model_type} model...")
        
        if model_type == 'gradient_boosting':
            params = self.model_config['parameters']
            model = GradientBoostingClassifier(
                n_estimators=params['n_estimators'],
                learning_rate=params['learning_rate'],
                max_depth=params['max_depth'],
                min_samples_split=params['min_samples_split'],
                random_state=params['random_state']
            )
        elif model_type == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=self.model_config['parameters']['n_estimators'],
                max_depth=self.model_config['parameters']['max_depth'],
                random_state=self.model_config['parameters']['random_state']
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        return model
    
    def evaluate_model(self, model, X, y, dataset_name='validation'):
        """Evaluate model and return metrics"""
        logger.info(f"Evaluating model on {dataset_name} set...")
        
        # Predictions
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1]
        
        # Calculate metrics
        metrics = {
            f'{dataset_name}_accuracy': accuracy_score(y, y_pred),
            f'{dataset_name}_precision': precision_score(y, y_pred, zero_division=0),
            f'{dataset_name}_recall': recall_score(y, y_pred, zero_division=0),
            f'{dataset_name}_f1_score': f1_score(y, y_pred, zero_division=0),
            f'{dataset_name}_roc_auc': roc_auc_score(y, y_pred_proba),
            f'{dataset_name}_log_loss': log_loss(y, y_pred_proba)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        
        # Log metrics
        logger.info(f"\n{dataset_name.upper()} METRICS:")
        for metric_name, value in metrics.items():
            logger.info(f"  {metric_name}: {value:.4f}")
        
        logger.info(f"\nConfusion Matrix:\n{cm}")
        
        return metrics, cm
    
    def train_model(self, train_df, val_df, test_df=None):
        """
        Train model with MLflow experiment tracking
        
        MLflow tracks:
        - Parameters: Model hyperparameters, feature engineering config
        - Metrics: Accuracy, precision, recall, F1, ROC-AUC, log loss
        - Artifacts: Model file, feature list, confusion matrix
        - Tags: Model version, training date, data version
        """
        logger.info("=" * 50)
        logger.info("Starting Model Training Pipeline")
        logger.info("=" * 50)
        
        # Start MLflow run
        with mlflow.start_run(run_name=f"churn_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            
            # Log parameters
            logger.info("Logging parameters to MLflow...")
            mlflow.log_params(self.model_config['parameters'])
            mlflow.log_param("model_type", self.model_config['type'])
            mlflow.log_param("embedding_dims", self.config['data']['feature_engineering']['embedding_dims'])
            mlflow.log_param("hash_buckets", self.config['data']['feature_engineering']['hash_buckets'])
            mlflow.log_param("train_samples", len(train_df))
            mlflow.log_param("val_samples", len(val_df))
            
            # Prepare features
            logger.info("Preparing features...")
            X_train, y_train, feature_cols = self.prepare_features(train_df)
            X_val, y_val, _ = self.prepare_features(val_df)
            
            logger.info(f"Training features shape: {X_train.shape}")
            logger.info(f"Number of features: {len(feature_cols)}")
            
            # Create and train model
            self.model = self.create_model()
            
            logger.info("Training model...")
            train_start = datetime.now()
            self.model.fit(X_train, y_train)
            train_duration = (datetime.now() - train_start).total_seconds()
            
            mlflow.log_metric("training_duration_seconds", train_duration)
            logger.info(f"Training completed in {train_duration:.2f} seconds")
            
            # Evaluate on training set
            train_metrics, train_cm = self.evaluate_model(self.model, X_train, y_train, 'train')
            
            # Evaluate on validation set
            val_metrics, val_cm = self.evaluate_model(self.model, X_val, y_val, 'validation')
            
            # Evaluate on test set if provided
            if test_df is not None:
                X_test, y_test, _ = self.prepare_features(test_df)
                test_metrics, test_cm = self.evaluate_model(self.model, X_test, y_test, 'test')
                
                # Log test metrics
                for metric_name, value in test_metrics.items():
                    mlflow.log_metric(metric_name, value)
            
            # Log all metrics to MLflow
            for metric_name, value in {**train_metrics, **val_metrics}.items():
                mlflow.log_metric(metric_name, value)
            
            # Feature importance
            if hasattr(self.model, 'feature_importances_'):
                feature_importance = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': self.model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                logger.info("\nTop 10 Important Features:")
                logger.info(feature_importance.head(10).to_string(index=False))
                
                # Save feature importance
                importance_path = Path('models/training/feature_importance.csv')
                importance_path.parent.mkdir(parents=True, exist_ok=True)
                feature_importance.to_csv(importance_path, index=False)
                mlflow.log_artifact(importance_path)
            
            # Save model artifacts
            logger.info("Saving model artifacts...")
            model_path = Path('models/training')
            model_path.mkdir(parents=True, exist_ok=True)
            
            # Save model
            joblib.dump(self.model, model_path / 'model.pkl')
            
            # Save feature columns
            joblib.dump(feature_cols, model_path / 'feature_columns.pkl')
            
            # Log model to MLflow
            mlflow.sklearn.log_model(
                self.model,
                "model",
                registered_model_name=self.model_config['registry']['model_name']
            )
            
            # Log artifacts
            mlflow.log_artifact(model_path / 'model.pkl')
            mlflow.log_artifact(model_path / 'feature_columns.pkl')
            
            # Add tags
            mlflow.set_tags({
                "model_type": self.model_config['type'],
                "training_date": datetime.now().isoformat(),
                "data_version": "1.0",
                "mlops_level": "2",
                "framework": "scikit-learn"
            })
            
            # Check if model meets production criteria
            val_accuracy = val_metrics['validation_accuracy']
            production_threshold = self.model_config['registry']['production_threshold']
            staging_threshold = self.model_config['registry']['staging_threshold']
            
            if val_accuracy >= production_threshold:
                logger.info(f"✓ Model meets PRODUCTION criteria (accuracy: {val_accuracy:.4f} >= {production_threshold})")
                mlflow.set_tag("stage", "production")
            elif val_accuracy >= staging_threshold:
                logger.info(f"✓ Model meets STAGING criteria (accuracy: {val_accuracy:.4f} >= {staging_threshold})")
                mlflow.set_tag("stage", "staging")
            else:
                logger.info(f"✗ Model does not meet staging criteria (accuracy: {val_accuracy:.4f} < {staging_threshold})")
                mlflow.set_tag("stage", "none")
            
            # Get run ID
            run_id = mlflow.active_run().info.run_id
            logger.info(f"\nMLflow Run ID: {run_id}")
            logger.info(f"MLflow UI: {self.mlflow_config['tracking_uri']}")
            
            logger.info("=" * 50)
            logger.info("Model Training Complete!")
            logger.info("=" * 50)
            
            return self.model, val_metrics
    
    def register_model(self, model_name=None, stage='Staging'):
        """
        Register model in MLflow Model Registry
        
        Model Registry provides:
        - Version control for models
        - Stage management (Staging, Production, Archived)
        - Model lineage tracking
        - Centralized model governance
        """
        if model_name is None:
            model_name = self.model_config['registry']['model_name']
        
        logger.info(f"Registering model '{model_name}' to stage '{stage}'...")
        
        # Get latest model version
        client = mlflow.tracking.MlflowClient()
        
        try:
            # Get latest versions
            latest_versions = client.get_latest_versions(model_name, stages=[stage])
            
            if latest_versions:
                version = latest_versions[0].version
                logger.info(f"Model '{model_name}' version {version} is in '{stage}' stage")
            else:
                logger.info(f"No model found in '{stage}' stage")
        
        except Exception as e:
            logger.warning(f"Could not retrieve model versions: {e}")
        
        logger.info("Model registration complete")


def main():
    """Main training pipeline"""
    logger.info("Starting MLOps Training Pipeline")
    
    # Load data
    logger.info("Loading datasets...")
    train_df = pd.read_parquet('data/raw/train.parquet')
    val_df = pd.read_parquet('data/raw/val.parquet')
    test_df = pd.read_parquet('data/raw/test.parquet')
    
    # Initialize feature engineer
    logger.info("Initializing feature engineering...")
    fe = FeatureEngineer()
    
    # Engineer features
    logger.info("Engineering features for training set...")
    train_processed = fe.engineer_features(train_df, fit=True, train_embeddings_flag=True)
    
    logger.info("Engineering features for validation set...")
    val_processed = fe.engineer_features(val_df, fit=False, train_embeddings_flag=False)
    
    logger.info("Engineering features for test set...")
    test_processed = fe.engineer_features(test_df, fit=False, train_embeddings_flag=False)
    
    # Save feature engineering artifacts
    fe.save_artifacts()
    
    # Save processed data
    logger.info("Saving processed datasets...")
    processed_path = Path('data/processed')
    processed_path.mkdir(parents=True, exist_ok=True)
    
    train_processed.to_parquet(processed_path / 'train_processed.parquet', index=False)
    val_processed.to_parquet(processed_path / 'val_processed.parquet', index=False)
    test_processed.to_parquet(processed_path / 'test_processed.parquet', index=False)
    
    # Initialize trainer
    trainer = ChurnModelTrainer()
    
    # Train model
    model, metrics = trainer.train_model(train_processed, val_processed, test_processed)
    
    # Register model
    trainer.register_model()
    
    print("\n" + "=" * 50)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 50)
    print(f"\nValidation Accuracy: {metrics['validation_accuracy']:.4f}")
    print(f"Validation F1 Score: {metrics['validation_f1_score']:.4f}")
    print(f"Validation ROC-AUC: {metrics['validation_roc_auc']:.4f}")
    print("\nModel artifacts saved to: models/training/")
    print(f"MLflow UI: http://localhost:5000")
    print("=" * 50)


if __name__ == "__main__":
    main()
