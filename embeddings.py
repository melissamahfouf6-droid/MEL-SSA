"""
Embeddings Design Pattern Implementation
For handling high-cardinality categorical feature: Departure Airport
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Dict, List, Tuple


class AirportEmbeddingModel:
    """
    Implements the Embeddings design pattern for categorical variables.
    Uses neural network embedding layers to learn dense representations.
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int = 16):
        """
        Initialize the embedding model.
        
        Args:
            vocab_size: Number of unique airports (vocabulary size)
            embedding_dim: Dimension of the embedding vector (default: 16)
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.airport_to_index = {}
        self.index_to_airport = {}
        self.model = None
        
    def build_vocabulary(self, airport_codes: List[str]):
        """
        Build vocabulary mapping from airport codes to indices.
        
        Args:
            airport_codes: List of unique airport codes
        """
        unique_airports = sorted(list(set(airport_codes)))
        
        # Reserve index 0 for unknown/unseen airports
        self.airport_to_index = {'<UNK>': 0}
        self.index_to_airport = {0: '<UNK>'}
        
        for idx, airport in enumerate(unique_airports, start=1):
            self.airport_to_index[airport] = idx
            self.index_to_airport[idx] = airport
        
        # Update vocab size to include <UNK> token
        self.vocab_size = len(self.airport_to_index)
    
    def encode_airports(self, airport_codes: List[str]) -> np.ndarray:
        """
        Convert airport codes to integer indices.
        
        Args:
            airport_codes: List of airport codes
        
        Returns:
            indices: Array of integer indices
        """
        indices = []
        for code in airport_codes:
            # Use 0 (<UNK>) for unseen airports
            idx = self.airport_to_index.get(code, 0)
            indices.append(idx)
        return np.array(indices)
    
    def create_embedding_layer(self) -> layers.Embedding:
        """
        Create a Keras embedding layer for airports.
        
        Returns:
            embedding_layer: Keras Embedding layer
        """
        embedding_layer = layers.Embedding(
            input_dim=self.vocab_size,
            output_dim=self.embedding_dim,
            input_length=1,
            name='airport_embedding'
        )
        return embedding_layer
    
    def build_simple_model(self, output_dim: int = 1):
        """
        Build a simple neural network with embedding layer for demonstration.
        
        Args:
            output_dim: Output dimension (1 for regression, e.g., delay prediction)
        """
        # Input: airport index
        airport_input = layers.Input(shape=(1,), name='airport_input')
        
        # Embedding layer: converts index to dense vector
        embedding = self.create_embedding_layer()(airport_input)
        
        # Flatten the embedding
        flatten = layers.Flatten()(embedding)
        
        # Dense layers for prediction
        dense1 = layers.Dense(64, activation='relu')(flatten)
        dense2 = layers.Dense(32, activation='relu')(dense1)
        output = layers.Dense(output_dim, name='delay_prediction')(dense2)
        
        # Create model
        self.model = keras.Model(inputs=airport_input, outputs=output)
        self.model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return self.model
    
    def build_multi_input_model(self):
        """
        Build a more realistic model with multiple inputs including embeddings.
        Demonstrates how embeddings integrate with other features.
        """
        # Airport embedding input
        airport_input = layers.Input(shape=(1,), name='airport_input')
        airport_embedding = self.create_embedding_layer()(airport_input)
        airport_flat = layers.Flatten()(airport_embedding)
        
        # Other numerical features (e.g., time, distance, weather)
        numerical_input = layers.Input(shape=(10,), name='numerical_features')
        
        # Concatenate embeddings with numerical features
        concatenated = layers.Concatenate()([airport_flat, numerical_input])
        
        # Dense layers
        dense1 = layers.Dense(128, activation='relu')(concatenated)
        dropout1 = layers.Dropout(0.3)(dense1)
        dense2 = layers.Dense(64, activation='relu')(dropout1)
        dropout2 = layers.Dropout(0.3)(dense2)
        dense3 = layers.Dense(32, activation='relu')(dropout2)
        
        # Output: predicted delay in minutes
        output = layers.Dense(1, name='delay_prediction')(dense3)
        
        self.model = keras.Model(
            inputs=[airport_input, numerical_input],
            outputs=output
        )
        self.model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return self.model
    
    def get_embedding_weights(self) -> np.ndarray:
        """
        Extract learned embedding weights from the model.
        
        Returns:
            embeddings: Array of shape (vocab_size, embedding_dim)
        """
        if self.model is None:
            raise ValueError("Model not built yet")
        
        embedding_layer = self.model.get_layer('airport_embedding')
        embeddings = embedding_layer.get_weights()[0]
        return embeddings
    
    def compare_embedding_dimensions(self):
        """
        Analyze the trade-offs of different embedding dimensions.
        """
        print("\n" + "=" * 80)
        print("EMBEDDING DIMENSION TRADE-OFF ANALYSIS")
        print("=" * 80)
        
        dimensions = [4, 8, 16, 32, 64, 128]
        
        print(f"\nVocabulary Size: {self.vocab_size} airports")
        print(f"\nOne-Hot Encoding Size: {self.vocab_size} dimensions (baseline)")
        print("\n" + "-" * 80)
        print(f"{'Embedding Dim':<15} {'Parameters':<15} {'Compression':<15} {'Expressiveness'}")
        print("-" * 80)
        
        for dim in dimensions:
            params = self.vocab_size * dim
            compression = self.vocab_size / dim
            
            # Heuristic for expressiveness
            if dim < 8:
                expressiveness = "Low (underfitting risk)"
            elif dim < 32:
                expressiveness = "Medium (balanced)"
            elif dim < 64:
                expressiveness = "High (good for complex patterns)"
            else:
                expressiveness = "Very High (overfitting risk)"
            
            print(f"{dim:<15} {params:<15,} {compression:<15.1f}x {expressiveness}")


def demonstrate_embeddings():
    """
    Demonstrate the Embeddings design pattern with examples.
    """
    print("=" * 80)
    print("EMBEDDINGS DESIGN PATTERN DEMONSTRATION")
    print("=" * 80)
    
    # Sample airport codes
    sample_airports = [
        'JFK', 'LAX', 'ORD', 'DFW', 'DEN', 'ATL', 'SFO', 'SEA', 'LAS', 'MCO',
        'EWR', 'CLT', 'PHX', 'IAH', 'MIA', 'BOS', 'MSP', 'DTW', 'PHL', 'LGA',
        'FLL', 'BWI', 'DCA', 'MDW', 'SAN', 'TPA', 'PDX', 'STL', 'HNL', 'AUS'
    ]
    
    # Simulate 347 airports
    all_airports = sample_airports + [f"AP{i:03d}" for i in range(347 - len(sample_airports))]
    
    print("\n1. BUILDING VOCABULARY:")
    print("-" * 80)
    embedding_model = AirportEmbeddingModel(vocab_size=len(all_airports), embedding_dim=16)
    embedding_model.build_vocabulary(all_airports)
    print(f"Vocabulary Size: {embedding_model.vocab_size} (including <UNK> token)")
    print(f"Embedding Dimension: {embedding_model.embedding_dim}")
    
    print("\n2. ENCODING EXAMPLES:")
    print("-" * 80)
    test_airports = ['JFK', 'LAX', 'ORD', 'UNSEEN']
    encoded = embedding_model.encode_airports(test_airports)
    for airport, idx in zip(test_airports, encoded):
        print(f"Airport: {airport:10s} -> Index: {idx:4d}")
    
    print("\n3. EMBEDDING LAYER ARCHITECTURE:")
    print("-" * 80)
    model = embedding_model.build_simple_model()
    print(model.summary())
    
    print("\n4. COMPARISON: ONE-HOT vs EMBEDDINGS:")
    print("-" * 80)
    vocab_size = embedding_model.vocab_size
    embedding_dim = embedding_model.embedding_dim
    
    one_hot_size = vocab_size
    embedding_size = embedding_dim
    
    print(f"One-Hot Encoding:")
    print(f"  - Dimensions per airport: {one_hot_size}")
    print(f"  - Sparsity: {(one_hot_size - 1) / one_hot_size:.2%}")
    print(f"  - Parameters (in embedding layer): {vocab_size * vocab_size:,}")
    print(f"  - Memory: ~{vocab_size * vocab_size * 4 / 1024 / 1024:.2f} MB (float32)")
    
    print(f"\nEmbedding Representation:")
    print(f"  - Dimensions per airport: {embedding_size}")
    print(f"  - Sparsity: 0% (dense representation)")
    print(f"  - Parameters (in embedding layer): {vocab_size * embedding_dim:,}")
    print(f"  - Memory: ~{vocab_size * embedding_dim * 4 / 1024:.2f} KB (float32)")
    print(f"  - Compression ratio: {one_hot_size / embedding_size:.1f}x")
    
    print("\n5. ADVANTAGES OF EMBEDDINGS:")
    print("-" * 80)
    print("✓ Dense representation (no sparse matrices)")
    print("✓ Learns relationships between airports (similar airports -> similar vectors)")
    print("✓ Dimensionality reduction (347 -> 16 dimensions)")
    print("✓ Fewer parameters to train")
    print("✓ Can capture semantic meaning (e.g., regional patterns)")
    print("✓ Generalizes better with limited data")
    
    # Dimension trade-off analysis
    embedding_model.compare_embedding_dimensions()
    
    print("\n6. MULTI-INPUT MODEL EXAMPLE:")
    print("-" * 80)
    multi_model = embedding_model.build_multi_input_model()
    print("Model with embeddings + numerical features:")
    print(multi_model.summary())


def analyze_embedding_dimension_tradeoff():
    """
    Detailed analysis of embedding dimension trade-offs.
    """
    print("\n" + "=" * 80)
    print("DETAILED EMBEDDING DIMENSION TRADE-OFF ANALYSIS")
    print("=" * 80)
    
    print("\nKEY CONSIDERATIONS:")
    print("-" * 80)
    
    print("\n1. TOO SMALL (e.g., dim=4):")
    print("   - Pros: Fewer parameters, faster training, less overfitting")
    print("   - Cons: Limited expressiveness, underfitting, can't capture complex patterns")
    print("   - Use case: Small datasets, simple relationships")
    
    print("\n2. MODERATE (e.g., dim=16-32):")
    print("   - Pros: Good balance, captures meaningful patterns, reasonable memory")
    print("   - Cons: May miss very subtle relationships")
    print("   - Use case: Most practical applications (RECOMMENDED)")
    
    print("\n3. LARGE (e.g., dim=64-128):")
    print("   - Pros: High expressiveness, captures complex patterns")
    print("   - Cons: More parameters, slower training, overfitting risk, needs more data")
    print("   - Use case: Large datasets, complex relationships")
    
    print("\n4. RULE OF THUMB:")
    print("   - embedding_dim ≈ (vocab_size)^0.25")
    print("   - For 347 airports: (347)^0.25 ≈ 4.3")
    print("   - Practical range: 8-32 dimensions")
    print("   - Start with 16 and tune based on validation performance")


if __name__ == "__main__":
    demonstrate_embeddings()
    analyze_embedding_dimension_tradeoff()
