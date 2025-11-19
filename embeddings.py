"""
Embeddings Implementation for High-Cardinality Categorical Variables
=====================================================================

This module implements the Embeddings design pattern for the "Departure Airport"
feature in a flight delay prediction model using neural networks.
"""

import numpy as np
from typing import List, Dict, Optional
import json


class EmbeddingLayer:
    """
    Simulates an embedding layer for categorical variables.

    In practice, this would be implemented using frameworks like TensorFlow or PyTorch,
    but this implementation demonstrates the core concepts.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, seed: int = 42):
        """
        Initialize the embedding layer.

        Args:
            vocab_size: Number of unique categories (e.g., 347 airports + 1 for unknown)
            embedding_dim: Dimension of the embedding vector
            seed: Random seed for reproducibility
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Initialize embedding matrix with small random values
        # Shape: (vocab_size, embedding_dim)
        np.random.seed(seed)
        self.embedding_matrix = np.random.randn(vocab_size, embedding_dim) * 0.01

    def embed(self, indices: np.ndarray) -> np.ndarray:
        """
        Look up embeddings for given indices.

        Args:
            indices: Array of category indices

        Returns:
            Embedding vectors for the given indices
        """
        return self.embedding_matrix[indices]

    def get_embedding_size(self) -> int:
        """Returns the total number of parameters in the embedding layer."""
        return self.vocab_size * self.embedding_dim


class AirportEmbeddingEncoder:
    """
    Manages airport code to embedding conversion with vocabulary handling.
    """

    def __init__(self, embedding_dim: int = 16, handle_unknown: bool = True):
        """
        Initialize the airport embedding encoder.

        Args:
            embedding_dim: Dimension of embedding vectors
            handle_unknown: Whether to reserve an index for unknown airports
        """
        self.embedding_dim = embedding_dim
        self.handle_unknown = handle_unknown
        self.airport_to_idx: Dict[str, int] = {}
        self.idx_to_airport: Dict[int, str] = {}
        self.unknown_idx = 0 if handle_unknown else None
        self.next_idx = 1 if handle_unknown else 0
        self.embedding_layer: Optional[EmbeddingLayer] = None

        if handle_unknown:
            self.airport_to_idx['<UNKNOWN>'] = 0
            self.idx_to_airport[0] = '<UNKNOWN>'

    def fit(self, airport_codes: List[str]):
        """
        Build vocabulary from training data.

        Args:
            airport_codes: List of airport codes in training data
        """
        for code in set(airport_codes):
            if code not in self.airport_to_idx:
                self.airport_to_idx[code] = self.next_idx
                self.idx_to_airport[self.next_idx] = code
                self.next_idx += 1

        # Initialize embedding layer
        vocab_size = self.next_idx
        self.embedding_layer = EmbeddingLayer(vocab_size, self.embedding_dim)

        print(f"Vocabulary built: {vocab_size} unique airports")
        print(f"Embedding dimension: {self.embedding_dim}")
        print(f"Total parameters: {vocab_size * self.embedding_dim:,}")

    def encode_single(self, airport_code: str) -> int:
        """
        Convert airport code to index.

        Args:
            airport_code: IATA airport code

        Returns:
            Index in vocabulary (or unknown index if not found)
        """
        if airport_code in self.airport_to_idx:
            return self.airport_to_idx[airport_code]
        elif self.handle_unknown:
            return self.unknown_idx
        else:
            raise ValueError(f"Unknown airport code: {airport_code}")

    def encode_batch(self, airport_codes: List[str]) -> np.ndarray:
        """
        Convert batch of airport codes to indices.

        Args:
            airport_codes: List of IATA airport codes

        Returns:
            Array of indices
        """
        return np.array([self.encode_single(code) for code in airport_codes])

    def get_embeddings(self, airport_codes: List[str]) -> np.ndarray:
        """
        Get embedding vectors for airport codes.

        Args:
            airport_codes: List of IATA airport codes

        Returns:
            Array of embedding vectors, shape (len(airport_codes), embedding_dim)
        """
        if self.embedding_layer is None:
            raise ValueError("Must call fit() before getting embeddings")

        indices = self.encode_batch(airport_codes)
        return self.embedding_layer.embed(indices)

    def get_embedding_stats(self) -> Dict:
        """
        Get statistics about the embedding layer.

        Returns:
            Dictionary with embedding statistics
        """
        vocab_size = len(self.airport_to_idx)
        total_params = vocab_size * self.embedding_dim

        # Compare to one-hot encoding
        one_hot_params = vocab_size  # Just the vocabulary size
        one_hot_sparse = 1 - (1 / vocab_size)  # Sparsity of one-hot encoding
        embedding_sparse = 0  # Embeddings are dense

        return {
            'vocab_size': vocab_size,
            'embedding_dim': self.embedding_dim,
            'total_parameters': total_params,
            'one_hot_size': vocab_size,
            'parameter_ratio': total_params / one_hot_params if one_hot_params > 0 else 0,
            'one_hot_sparsity': one_hot_sparse,
            'embedding_sparsity': embedding_sparse
        }


def demonstrate_embeddings():
    """
    Demonstrate the embeddings implementation with example airport codes.
    """
    print("=" * 80)
    print("EMBEDDINGS DEMONSTRATION")
    print("=" * 80)

    # Major US airports (sample of 347 possible airports)
    airports = [
        "JFK", "LAX", "ORD", "DFW", "DEN", "ATL", "SFO", "SEA", "LAS", "MCO",
        "EWR", "BOS", "MSP", "DTW", "PHL", "LGA", "FLL", "BWI", "DCA", "IAD",
        "MDW", "SAN", "TPA", "PDX", "STL", "HNL", "AUS", "BNA", "OAK", "MIA",
        "PHX", "CLT", "MCI", "SLC", "RDU", "CMH", "SAT", "SMF", "DAL", "HOU"
    ]

    # Test with different embedding dimensions
    print("\n" + "=" * 80)
    print("COMPARISON OF EMBEDDING DIMENSIONS")
    print("=" * 80)

    for embed_dim in [4, 8, 16, 32, 64]:
        print(f"\n{'-' * 80}")
        print(f"Embedding Dimension: {embed_dim}")
        print('-' * 80)

        encoder = AirportEmbeddingEncoder(embedding_dim=embed_dim)
        encoder.fit(airports)

        stats = encoder.get_embedding_stats()
        print(f"Vocabulary size: {stats['vocab_size']}")
        print(f"Total parameters: {stats['total_parameters']:,}")
        print(f"One-hot encoding size: {stats['one_hot_size']}")
        print(f"Parameter ratio (embedding/one-hot): {stats['parameter_ratio']:.2f}x")
        print(f"One-hot sparsity: {stats['one_hot_sparsity']:.2%}")
        print(f"Embedding sparsity: {stats['embedding_sparsity']:.2%} (dense)")

        # Show memory comparison for 347 airports
        full_vocab_size = 348  # 347 airports + 1 unknown
        one_hot_memory = full_vocab_size * 4  # 4 bytes per float32
        embedding_memory = full_vocab_size * embed_dim * 4
        print(f"\nMemory per sample (347 airports):")
        print(f"  One-hot: {one_hot_memory:,} bytes ({one_hot_memory/1024:.2f} KB)")
        print(f"  Embedding: {embedding_memory:,} bytes ({embedding_memory/1024:.2f} KB)")
        print(f"  Memory ratio: {embedding_memory/one_hot_memory:.2f}x")

    # Detailed demonstration with 16-dimensional embeddings
    print("\n" + "=" * 80)
    print("DETAILED EMBEDDING EXAMPLE (16-D)")
    print("=" * 80)

    encoder = AirportEmbeddingEncoder(embedding_dim=16)
    encoder.fit(airports)

    # Show index mapping
    print("\nAirport Code -> Index Mapping (first 10):")
    print("-" * 40)
    for airport in list(encoder.airport_to_idx.keys())[:11]:
        idx = encoder.airport_to_idx[airport]
        print(f"{airport:10s} -> Index {idx:3d}")

    # Get embeddings
    print("\n" + "-" * 40)
    print("Embedding Vectors:")
    print("-" * 40)
    test_airports = ["JFK", "LAX", "ORD"]
    embeddings = encoder.get_embeddings(test_airports)

    for airport, embedding in zip(test_airports, embeddings):
        idx = encoder.encode_single(airport)
        print(f"\n{airport} (index {idx}):")
        print(f"  Embedding shape: {embedding.shape}")
        print(f"  Vector (first 8 values): {embedding[:8]}")
        print(f"  L2 norm: {np.linalg.norm(embedding):.4f}")

    # Cold start test
    print("\n" + "-" * 40)
    print("Cold Start Test (unseen airports):")
    print("-" * 40)
    unseen_airports = ["ZZZ", "ABC", "XYZ"]
    unseen_embeddings = encoder.get_embeddings(unseen_airports)

    for airport, embedding in zip(unseen_airports, unseen_embeddings):
        idx = encoder.encode_single(airport)
        print(f"{airport} -> Index {idx} (<UNKNOWN>)")
        print(f"  Uses default unknown embedding")

    # Batch processing
    print("\n" + "-" * 40)
    print("Batch Processing:")
    print("-" * 40)
    batch_airports = ["JFK", "LAX", "ORD", "DFW", "ATL"]
    batch_embeddings = encoder.get_embeddings(batch_airports)
    print(f"Batch size: {len(batch_airports)}")
    print(f"Embedding matrix shape: {batch_embeddings.shape}")
    print(f"Total values: {batch_embeddings.size}")
    print(f"Memory usage: {batch_embeddings.nbytes} bytes")


def compare_approaches():
    """
    Compare one-hot encoding vs embeddings for high-cardinality features.
    """
    print("\n" + "=" * 80)
    print("ONE-HOT ENCODING VS EMBEDDINGS COMPARISON")
    print("=" * 80)

    num_airports = 347
    embedding_dims = [8, 16, 32, 64]

    print(f"\nScenario: {num_airports} unique airports\n")
    print(f"{'Approach':<25} {'Dimensions':<15} {'Parameters':<15} {'Sparsity':<15}")
    print("-" * 70)

    # One-hot encoding
    one_hot_dims = num_airports
    one_hot_params = num_airports
    one_hot_sparsity = (num_airports - 1) / num_airports
    print(f"{'One-Hot Encoding':<25} {one_hot_dims:<15,} {one_hot_params:<15,} {one_hot_sparsity:<15.2%}")

    # Embeddings with different dimensions
    for embed_dim in embedding_dims:
        total_params = (num_airports + 1) * embed_dim  # +1 for unknown token
        sparsity = 0.0  # Dense representation
        reduction = (1 - embed_dim / one_hot_dims) * 100
        print(f"{'Embedding (dim=' + str(embed_dim) + ')':<25} {embed_dim:<15,} {total_params:<15,} {sparsity:<15.2%}")

    print("\n" + "=" * 80)
    print("KEY TRADE-OFFS")
    print("=" * 80)
    print("""
Embedding Dimension Selection Trade-offs:

1. TOO SMALL (e.g., dim=4):
   ✗ Insufficient capacity to capture airport relationships
   ✗ Underfitting - cannot distinguish between airports
   ✓ Very low parameter count
   ✓ Fast training and inference

2. OPTIMAL (e.g., dim=16-32):
   ✓ Good balance of capacity and efficiency
   ✓ Can capture meaningful relationships (hub vs regional, timezone, etc.)
   ✓ Reasonable parameter count
   ✓ Generalizes well

3. TOO LARGE (e.g., dim=128):
   ✓ High representational capacity
   ✗ Overfitting risk with limited training data
   ✗ High parameter count → more training data needed
   ✗ Slower training and inference
   ✗ Diminishing returns on model accuracy

Rule of Thumb:
  embedding_dim ≈ ⌈(vocab_size)^0.25⌉ to ⌈sqrt(vocab_size)/2⌉
  For 347 airports: 4-10 dimensions (minimal) or 16-32 (recommended)
""")


if __name__ == "__main__":
    demonstrate_embeddings()
    compare_approaches()
