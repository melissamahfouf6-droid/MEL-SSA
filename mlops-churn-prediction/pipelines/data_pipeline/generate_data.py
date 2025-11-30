"""
Synthetic Data Generator for E-Commerce Customer Churn Prediction
Generates high-cardinality categorical features for MLOps demonstration
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import yaml
import os
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ChurnDataGenerator:
    """Generate synthetic e-commerce customer churn data with high-cardinality features"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize data generator with configuration"""
        self.config = self._load_config(config_path)
        self.data_config = self.config['data']
        self.random_seed = self.data_config['generation']['random_seed']
        np.random.seed(self.random_seed)
        
        logger.info("ChurnDataGenerator initialized")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def generate_high_cardinality_features(self, n_samples):
        """
        Generate high-cardinality categorical features
        
        Design Pattern: High-Cardinality Features
        - product_id: 10,000+ unique products
        - user_id: 50,000+ unique users
        - location_code: 5,000+ unique locations
        """
        logger.info("Generating high-cardinality features...")
        
        cardinality = self.data_config['high_cardinality']
        
        # Product IDs (Zipf distribution - some products more popular)
        product_ids = np.random.zipf(1.5, n_samples) % cardinality['product_id_cardinality']
        product_ids = [f"PROD_{pid:05d}" for pid in product_ids]
        
        # User IDs (uniform distribution)
        user_ids = np.random.randint(0, cardinality['user_id_cardinality'], n_samples)
        user_ids = [f"USER_{uid:06d}" for uid in user_ids]
        
        # Location codes (geographic clustering)
        location_codes = np.random.zipf(1.3, n_samples) % cardinality['location_code_cardinality']
        location_codes = [f"LOC_{loc:04d}" for loc in location_codes]
        
        return {
            'product_id': product_ids,
            'user_id': user_ids,
            'location_code': location_codes
        }
    
    def generate_categorical_features(self, n_samples):
        """Generate standard categorical features for feature crosses"""
        logger.info("Generating categorical features...")
        
        # User segments
        user_segments = np.random.choice(
            ['Premium', 'Standard', 'Basic', 'New'],
            n_samples,
            p=[0.15, 0.35, 0.35, 0.15]
        )
        
        # Product categories
        product_categories = np.random.choice(
            ['Electronics', 'Fashion', 'Home', 'Books', 'Sports', 'Beauty'],
            n_samples,
            p=[0.25, 0.20, 0.15, 0.15, 0.15, 0.10]
        )
        
        # Purchase channels
        channels = np.random.choice(
            ['Web', 'Mobile', 'App', 'Store'],
            n_samples,
            p=[0.30, 0.35, 0.25, 0.10]
        )
        
        # Payment methods
        payment_methods = np.random.choice(
            ['Credit Card', 'Debit Card', 'PayPal', 'Wallet', 'COD'],
            n_samples,
            p=[0.35, 0.25, 0.15, 0.15, 0.10]
        )
        
        return {
            'user_segment': user_segments,
            'product_category': product_categories,
            'channel': channels,
            'payment_method': payment_methods
        }
    
    def generate_numerical_features(self, n_samples):
        """Generate numerical features"""
        logger.info("Generating numerical features...")
        
        # Customer age (18-75)
        ages = np.random.normal(38, 12, n_samples).clip(18, 75).astype(int)
        
        # Account age in days (0-3650, ~10 years)
        account_ages = np.random.exponential(365, n_samples).clip(0, 3650).astype(int)
        
        # Total purchases (0-100)
        total_purchases = np.random.negative_binomial(5, 0.3, n_samples).clip(0, 100)
        
        # Total spend (0-10000)
        total_spend = np.random.gamma(2, 500, n_samples).clip(0, 10000)
        
        # Days since last purchase (0-365)
        days_since_last_purchase = np.random.exponential(30, n_samples).clip(0, 365).astype(int)
        
        # Average order value
        avg_order_value = np.where(
            total_purchases > 0,
            total_spend / total_purchases,
            0
        )
        
        # Purchase frequency (purchases per month)
        purchase_frequency = np.where(
            account_ages > 0,
            (total_purchases / account_ages) * 30,
            0
        )
        
        # Customer lifetime value
        clv = total_spend * (1 + purchase_frequency)
        
        # Engagement score (0-100)
        engagement_score = np.random.beta(2, 5, n_samples) * 100
        
        # Support tickets
        support_tickets = np.random.poisson(1.5, n_samples)
        
        # Returns count
        returns = np.random.poisson(0.5, n_samples)
        
        return {
            'age': ages,
            'account_age_days': account_ages,
            'total_purchases': total_purchases,
            'total_spend': total_spend,
            'days_since_last_purchase': days_since_last_purchase,
            'avg_order_value': avg_order_value,
            'purchase_frequency': purchase_frequency,
            'customer_lifetime_value': clv,
            'engagement_score': engagement_score,
            'support_tickets': support_tickets,
            'returns': returns
        }
    
    def generate_temporal_features(self, n_samples):
        """Generate temporal features"""
        logger.info("Generating temporal features...")
        
        # Registration dates (last 3 years)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=1095)
        
        registration_dates = [
            start_date + timedelta(days=np.random.randint(0, 1095))
            for _ in range(n_samples)
        ]
        
        # Last purchase dates
        last_purchase_dates = [
            reg_date + timedelta(days=np.random.randint(0, 365))
            for reg_date in registration_dates
        ]
        
        return {
            'registration_date': registration_dates,
            'last_purchase_date': last_purchase_dates,
            'registration_month': [d.month for d in registration_dates],
            'registration_day_of_week': [d.weekday() for d in registration_dates]
        }
    
    def generate_target(self, df):
        """
        Generate churn target based on features
        Business logic: Customers are more likely to churn if:
        - Low engagement score
        - High days since last purchase
        - Low purchase frequency
        - High support tickets
        - High returns
        """
        logger.info("Generating churn target...")
        
        # Calculate churn probability based on features
        churn_prob = np.zeros(len(df))
        
        # Days since last purchase (higher = more likely to churn)
        churn_prob += (df['days_since_last_purchase'] / 365) * 0.3
        
        # Engagement score (lower = more likely to churn)
        churn_prob += (1 - df['engagement_score'] / 100) * 0.25
        
        # Purchase frequency (lower = more likely to churn)
        churn_prob += (1 - np.clip(df['purchase_frequency'], 0, 1)) * 0.2
        
        # Support tickets (higher = more likely to churn)
        churn_prob += np.clip(df['support_tickets'] / 10, 0, 1) * 0.15
        
        # Returns (higher = more likely to churn)
        churn_prob += np.clip(df['returns'] / 5, 0, 1) * 0.1
        
        # Add some randomness
        churn_prob += np.random.normal(0, 0.1, len(df))
        churn_prob = np.clip(churn_prob, 0, 1)
        
        # Generate binary target
        churn = (np.random.random(len(df)) < churn_prob).astype(int)
        
        logger.info(f"Churn rate: {churn.mean():.2%}")
        
        return churn
    
    def generate_dataset(self):
        """Generate complete dataset"""
        logger.info("Starting dataset generation...")
        
        n_samples = self.data_config['generation']['num_samples']
        
        # Generate all features
        high_card_features = self.generate_high_cardinality_features(n_samples)
        categorical_features = self.generate_categorical_features(n_samples)
        numerical_features = self.generate_numerical_features(n_samples)
        temporal_features = self.generate_temporal_features(n_samples)
        
        # Combine into DataFrame
        data = {**high_card_features, **categorical_features, **numerical_features, **temporal_features}
        df = pd.DataFrame(data)
        
        # Generate target
        df['churn'] = self.generate_target(df)
        
        # Add metadata
        df['data_version'] = '1.0'
        df['generated_at'] = datetime.now()
        
        logger.info(f"Dataset generated: {df.shape}")
        logger.info(f"Columns: {list(df.columns)}")
        
        return df
    
    def split_dataset(self, df):
        """Split dataset into train, validation, and test sets"""
        logger.info("Splitting dataset...")
        
        splits = self.data_config['generation']
        train_split = splits['train_split']
        val_split = splits['val_split']
        
        # Shuffle
        df = df.sample(frac=1, random_state=self.random_seed).reset_index(drop=True)
        
        n = len(df)
        train_end = int(n * train_split)
        val_end = int(n * (train_split + val_split))
        
        train_df = df[:train_end]
        val_df = df[train_end:val_end]
        test_df = df[val_end:]
        
        logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def save_datasets(self, train_df, val_df, test_df):
        """Save datasets to disk"""
        logger.info("Saving datasets...")
        
        # Create directories
        raw_path = Path(self.data_config['raw_data_path'])
        raw_path.mkdir(parents=True, exist_ok=True)
        
        # Save as parquet for efficiency
        train_df.to_parquet(raw_path / 'train.parquet', index=False)
        val_df.to_parquet(raw_path / 'val.parquet', index=False)
        test_df.to_parquet(raw_path / 'test.parquet', index=False)
        
        # Also save as CSV for inspection
        train_df.head(1000).to_csv(raw_path / 'train_sample.csv', index=False)
        
        logger.info(f"Datasets saved to {raw_path}")
    
    def generate_and_save(self):
        """Main method to generate and save datasets"""
        logger.info("=" * 50)
        logger.info("Starting Data Generation Pipeline")
        logger.info("=" * 50)
        
        # Generate dataset
        df = self.generate_dataset()
        
        # Split dataset
        train_df, val_df, test_df = self.split_dataset(df)
        
        # Save datasets
        self.save_datasets(train_df, val_df, test_df)
        
        logger.info("=" * 50)
        logger.info("Data Generation Complete!")
        logger.info("=" * 50)
        
        return train_df, val_df, test_df


def main():
    """Main execution function"""
    generator = ChurnDataGenerator()
    train_df, val_df, test_df = generator.generate_and_save()
    
    # Print summary statistics
    print("\n" + "=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)
    print(f"\nTrain Set Shape: {train_df.shape}")
    print(f"Validation Set Shape: {val_df.shape}")
    print(f"Test Set Shape: {test_df.shape}")
    print(f"\nChurn Rate (Train): {train_df['churn'].mean():.2%}")
    print(f"Churn Rate (Val): {val_df['churn'].mean():.2%}")
    print(f"Churn Rate (Test): {test_df['churn'].mean():.2%}")
    print("\nHigh-Cardinality Features:")
    print(f"  - Unique Products: {train_df['product_id'].nunique()}")
    print(f"  - Unique Users: {train_df['user_id'].nunique()}")
    print(f"  - Unique Locations: {train_df['location_code'].nunique()}")
    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
