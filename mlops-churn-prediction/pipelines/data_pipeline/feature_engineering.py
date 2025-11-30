"""
Feature Engineering Pipeline
Implements ML Design Patterns:
1. Embeddings Pattern - for high-cardinality features
2. Hashed Feature Pattern - for location codes
3. Feature Cross Pattern - for interaction features
"""

import numpy as np
import pandas as pd
import mmh3  # MurmurHash3 for feature hashing
from sklearn.preprocessing import LabelEncoder, StandardScaler
import yaml
import logging
import joblib
from pathlib import Path
import tensorflow as tf
from tensorflow import keras

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering with ML design patterns"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize feature engineer"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.feature_config = self.config['data']['feature_engineering']
        self.embedding_dims = self.feature_config['embedding_dims']
        self.hash_buckets = self.feature_config['hash_buckets']
        
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.embedding_models = {}
        
        logger.info("FeatureEngineer initialized")
    
    def create_feature_crosses(self, df):
        """
        Design Pattern: Feature Cross
        Create interaction features by concatenating categorical features
        
        Benefits:
        - Captures non-linear relationships
        - Model learns interactions faster
        - Improves prediction accuracy
        """
        logger.info("Creating feature crosses...")
        
        df = df.copy()
        
        # Feature cross: user_segment × product_category
        df['user_segment_X_product_category'] = (
            df['user_segment'].astype(str) + '_X_' + df['product_category'].astype(str)
        )
        
        # Feature cross: age_bucket × purchase_frequency
        # First, bucket age
        df['age_bucket'] = pd.cut(
            df['age'],
            bins=[0, 25, 35, 45, 55, 100],
            labels=['18-25', '26-35', '36-45', '46-55', '55+']
        )
        
        # Bucket purchase frequency
        df['purchase_freq_bucket'] = pd.cut(
            df['purchase_frequency'],
            bins=[-np.inf, 0.1, 0.5, 1.0, np.inf],
            labels=['Very Low', 'Low', 'Medium', 'High']
        )
        
        df['age_X_purchase_freq'] = (
            df['age_bucket'].astype(str) + '_X_' + df['purchase_freq_bucket'].astype(str)
        )
        
        # Feature cross: channel × payment_method
        df['channel_X_payment'] = (
            df['channel'].astype(str) + '_X_' + df['payment_method'].astype(str)
        )
        
        logger.info(f"Created {3} feature crosses")
        
        return df
    
    def apply_feature_hashing(self, df, column, n_buckets):
        """
        Design Pattern: Hashed Feature
        Convert categorical features into fixed-size buckets using hash function
        
        Benefits:
        - Constant memory footprint
        - Handles unseen categories gracefully
        - Fast computation
        
        Trade-offs:
        - Hash collisions (multiple values map to same bucket)
        - Potential loss of model accuracy
        """
        logger.info(f"Applying feature hashing to {column}...")
        
        def hash_feature(value):
            """Hash a feature value to a bucket using MurmurHash3"""
            # MurmurHash3 is fast and has good distribution properties
            hash_value = mmh3.hash(str(value), signed=False)
            return hash_value % n_buckets
        
        hashed_column = f"{column}_hashed"
        df[hashed_column] = df[column].apply(hash_feature)
        
        logger.info(f"Hashed {column} into {n_buckets} buckets")
        logger.info(f"Unique values before: {df[column].nunique()}")
        logger.info(f"Unique buckets after: {df[hashed_column].nunique()}")
        
        return df
    
    def prepare_embedding_data(self, df, column):
        """Prepare data for embedding learning"""
        if column not in self.label_encoders:
            self.label_encoders[column] = LabelEncoder()
            encoded = self.label_encoders[column].fit_transform(df[column])
        else:
            # Handle unseen categories
            known_classes = set(self.label_encoders[column].classes_)
            df_copy = df.copy()
            df_copy.loc[~df_copy[column].isin(known_classes), column] = self.label_encoders[column].classes_[0]
            encoded = self.label_encoders[column].transform(df_copy[column])
        
        return encoded
    
    def create_embedding_model(self, vocab_size, embedding_dim, column_name):
        """
        Design Pattern: Embeddings
        Create a neural network to learn dense representations of high-cardinality features
        
        Benefits:
        - Reduces dimensionality (10,000 categories → 32 dimensions)
        - Captures semantic relationships
        - Learned via gradient descent
        - Enables transfer learning
        
        Example: product_id with 10,000 unique values → 32-dimensional vector
        """
        logger.info(f"Creating embedding model for {column_name}...")
        logger.info(f"Vocab size: {vocab_size}, Embedding dim: {embedding_dim}")
        
        # Simple autoencoder-style model to learn embeddings
        model = keras.Sequential([
            keras.layers.Embedding(
                input_dim=vocab_size + 1,  # +1 for unknown tokens
                output_dim=embedding_dim,
                name=f'{column_name}_embedding'
            ),
            keras.layers.GlobalAveragePooling1D(),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_embeddings(self, df, column, target_column='churn', epochs=10):
        """
        Train embedding model using the target variable
        This learns meaningful representations that are predictive of churn
        """
        logger.info(f"Training embeddings for {column}...")
        
        # Prepare data
        encoded = self.prepare_embedding_data(df, column)
        vocab_size = len(self.label_encoders[column].classes_)
        embedding_dim = self.embedding_dims[column]
        
        # Create model
        model = self.create_embedding_model(vocab_size, embedding_dim, column)
        
        # Train
        X = encoded.reshape(-1, 1)
        y = df[target_column].values
        
        history = model.fit(
            X, y,
            epochs=epochs,
            batch_size=256,
            validation_split=0.2,
            verbose=0
        )
        
        self.embedding_models[column] = model
        
        logger.info(f"Embedding training complete for {column}")
        logger.info(f"Final accuracy: {history.history['accuracy'][-1]:.4f}")
        
        return model
    
    def extract_embeddings(self, df, column):
        """Extract learned embeddings from trained model"""
        logger.info(f"Extracting embeddings for {column}...")
        
        if column not in self.embedding_models:
            raise ValueError(f"No embedding model found for {column}. Train first.")
        
        # Prepare data
        encoded = self.prepare_embedding_data(df, column)
        X = encoded.reshape(-1, 1)
        
        # Get embedding layer
        embedding_layer = self.embedding_models[column].layers[0]
        
        # Extract embeddings
        embeddings = embedding_layer(X).numpy()
        
        # If embeddings are 3D, flatten
        if len(embeddings.shape) == 3:
            embeddings = embeddings.reshape(embeddings.shape[0], -1)
        
        # Create column names
        embedding_dim = embeddings.shape[1]
        embedding_cols = [f"{column}_emb_{i}" for i in range(embedding_dim)]
        
        # Add to dataframe
        embedding_df = pd.DataFrame(embeddings, columns=embedding_cols, index=df.index)
        
        logger.info(f"Extracted {embedding_dim}-dimensional embeddings for {column}")
        
        return embedding_df
    
    def encode_categorical_features(self, df, fit=True):
        """Encode standard categorical features"""
        logger.info("Encoding categorical features...")
        
        df = df.copy()
        categorical_cols = ['user_segment', 'product_category', 'channel', 'payment_method',
                           'user_segment_X_product_category', 'age_X_purchase_freq', 
                           'channel_X_payment']
        
        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    if col not in self.label_encoders:
                        self.label_encoders[col] = LabelEncoder()
                        df[f"{col}_encoded"] = self.label_encoders[col].fit_transform(df[col])
                    else:
                        df[f"{col}_encoded"] = self.label_encoders[col].transform(df[col])
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        known_classes = set(self.label_encoders[col].classes_)
                        df_copy = df.copy()
                        df_copy.loc[~df_copy[col].isin(known_classes), col] = self.label_encoders[col].classes_[0]
                        df[f"{col}_encoded"] = self.label_encoders[col].transform(df_copy[col])
        
        return df
    
    def scale_numerical_features(self, df, fit=True):
        """Scale numerical features"""
        logger.info("Scaling numerical features...")
        
        df = df.copy()
        numerical_cols = ['age', 'account_age_days', 'total_purchases', 'total_spend',
                         'days_since_last_purchase', 'avg_order_value', 'purchase_frequency',
                         'customer_lifetime_value', 'engagement_score', 'support_tickets', 'returns']
        
        existing_cols = [col for col in numerical_cols if col in df.columns]
        
        if fit:
            scaled_values = self.scaler.fit_transform(df[existing_cols])
        else:
            scaled_values = self.scaler.transform(df[existing_cols])
        
        scaled_df = pd.DataFrame(
            scaled_values,
            columns=[f"{col}_scaled" for col in existing_cols],
            index=df.index
        )
        
        return pd.concat([df, scaled_df], axis=1)
    
    def engineer_features(self, df, fit=True, train_embeddings_flag=False):
        """
        Main feature engineering pipeline
        
        Steps:
        1. Create feature crosses
        2. Apply feature hashing to location_code
        3. Train/extract embeddings for product_id and user_id
        4. Encode categorical features
        5. Scale numerical features
        """
        logger.info("=" * 50)
        logger.info("Starting Feature Engineering Pipeline")
        logger.info("=" * 50)
        
        df = df.copy()
        
        # Step 1: Feature crosses
        df = self.create_feature_crosses(df)
        
        # Step 2: Feature hashing for location_code
        df = self.apply_feature_hashing(
            df, 
            'location_code', 
            self.hash_buckets['location_code']
        )
        
        # Step 3: Embeddings for high-cardinality features
        if train_embeddings_flag and fit:
            # Train embeddings
            for column in ['product_id', 'user_id']:
                self.train_embeddings(df, column, epochs=5)
        
        # Extract embeddings
        embedding_dfs = []
        for column in ['product_id', 'user_id']:
            if column in self.embedding_models:
                emb_df = self.extract_embeddings(df, column)
                embedding_dfs.append(emb_df)
        
        # Step 4: Encode categorical features
        df = self.encode_categorical_features(df, fit=fit)
        
        # Step 5: Scale numerical features
        df = self.scale_numerical_features(df, fit=fit)
        
        # Combine all features
        if embedding_dfs:
            df = pd.concat([df] + embedding_dfs, axis=1)
        
        logger.info("=" * 50)
        logger.info("Feature Engineering Complete!")
        logger.info(f"Final shape: {df.shape}")
        logger.info("=" * 50)
        
        return df
    
    def save_artifacts(self, output_path='models/training'):
        """Save feature engineering artifacts"""
        logger.info("Saving feature engineering artifacts...")
        
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save label encoders
        joblib.dump(self.label_encoders, output_path / 'label_encoders.pkl')
        
        # Save scaler
        joblib.dump(self.scaler, output_path / 'scaler.pkl')
        
        # Save embedding models
        for column, model in self.embedding_models.items():
            model.save(output_path / f'{column}_embedding_model.h5')
        
        logger.info(f"Artifacts saved to {output_path}")
    
    def load_artifacts(self, input_path='models/training'):
        """Load feature engineering artifacts"""
        logger.info("Loading feature engineering artifacts...")
        
        input_path = Path(input_path)
        
        # Load label encoders
        self.label_encoders = joblib.load(input_path / 'label_encoders.pkl')
        
        # Load scaler
        self.scaler = joblib.load(input_path / 'scaler.pkl')
        
        # Load embedding models
        for column in ['product_id', 'user_id']:
            model_path = input_path / f'{column}_embedding_model.h5'
            if model_path.exists():
                self.embedding_models[column] = keras.models.load_model(model_path)
        
        logger.info(f"Artifacts loaded from {input_path}")


def main():
    """Test feature engineering pipeline"""
    # Load data
    train_df = pd.read_parquet('data/raw/train.parquet')
    
    # Initialize feature engineer
    fe = FeatureEngineer()
    
    # Engineer features
    train_processed = fe.engineer_features(train_df, fit=True, train_embeddings_flag=True)
    
    # Save artifacts
    fe.save_artifacts()
    
    # Save processed data
    output_path = Path('data/processed')
    output_path.mkdir(parents=True, exist_ok=True)
    train_processed.to_parquet(output_path / 'train_processed.parquet', index=False)
    
    print("\nFeature Engineering Summary:")
    print(f"Original shape: {train_df.shape}")
    print(f"Processed shape: {train_processed.shape}")
    print(f"New features created: {train_processed.shape[1] - train_df.shape[1]}")


if __name__ == "__main__":
    main()
