"""
Hashed Feature Implementation for High-Cardinality Categorical Variables
=========================================================================

This module implements the Hashed Feature design pattern for the "Departure Airport"
feature in a flight delay prediction model.
"""

import hashlib
from typing import List, Dict
import numpy as np


class HashedFeatureEncoder:
    """
    Implements the Hashed Feature design pattern for high-cardinality categorical variables.

    The hashing trick maps categorical values (like IATA airport codes) to a fixed number
    of buckets using a hash function, solving issues with high cardinality, incomplete
    vocabulary, and cold start problems.
    """

    def __init__(self, num_buckets: int = 100):
        """
        Initialize the hashed feature encoder.

        Args:
            num_buckets: Number of hash buckets (default: 100)
        """
        self.num_buckets = num_buckets
        self.collision_stats = {}  # Track collisions for analysis

    def hash_feature(self, airport_code: str) -> int:
        """
        Hash an airport IATA code to a bucket index.

        Args:
            airport_code: IATA airport code (e.g., "JFK", "LAX", "ORD")

        Returns:
            Bucket index in range [0, num_buckets-1]
        """
        # Use MD5 hash for consistent, deterministic mapping
        hash_object = hashlib.md5(airport_code.encode())
        hash_hex = hash_object.hexdigest()
        # Convert hex to integer and apply modulo to get bucket index
        bucket_index = int(hash_hex, 16) % self.num_buckets

        # Track which airports map to this bucket (for collision analysis)
        if bucket_index not in self.collision_stats:
            self.collision_stats[bucket_index] = []
        if airport_code not in self.collision_stats[bucket_index]:
            self.collision_stats[bucket_index].append(airport_code)

        return bucket_index

    def encode_single(self, airport_code: str) -> np.ndarray:
        """
        Encode a single airport code as a one-hot vector over hash buckets.

        Args:
            airport_code: IATA airport code

        Returns:
            One-hot encoded vector of length num_buckets
        """
        bucket_index = self.hash_feature(airport_code)
        one_hot = np.zeros(self.num_buckets)
        one_hot[bucket_index] = 1
        return one_hot

    def encode_batch(self, airport_codes: List[str]) -> np.ndarray:
        """
        Encode a batch of airport codes.

        Args:
            airport_codes: List of IATA airport codes

        Returns:
            Matrix of shape (len(airport_codes), num_buckets)
        """
        return np.array([self.encode_single(code) for code in airport_codes])

    def get_collision_report(self) -> Dict:
        """
        Generate a report on hash collisions.

        Returns:
            Dictionary containing collision statistics
        """
        total_buckets_used = len(self.collision_stats)
        collisions = {k: v for k, v in self.collision_stats.items() if len(v) > 1}
        num_collisions = len(collisions)

        return {
            'num_buckets': self.num_buckets,
            'buckets_used': total_buckets_used,
            'buckets_with_collisions': num_collisions,
            'collision_rate': num_collisions / total_buckets_used if total_buckets_used > 0 else 0,
            'collision_examples': dict(list(collisions.items())[:5])  # Show first 5 collisions
        }


def demonstrate_hashed_features():
    """
    Demonstrate the hashed feature implementation with example airport codes.
    """
    print("=" * 80)
    print("HASHED FEATURE DEMONSTRATION")
    print("=" * 80)

    # Major US airports (sample of 347 possible airports)
    airports = [
        "JFK", "LAX", "ORD", "DFW", "DEN", "ATL", "SFO", "SEA", "LAS", "MCO",
        "EWR", "BOS", "MSP", "DTW", "PHL", "LGA", "FLL", "BWI", "DCA", "IAD",
        "MDW", "SAN", "TPA", "PDX", "STL", "HNL", "AUS", "BNA", "OAK", "MIA"
    ]

    # Test with different bucket sizes
    for num_buckets in [50, 100, 200]:
        print(f"\n{'=' * 80}")
        print(f"Testing with {num_buckets} buckets")
        print('=' * 80)

        encoder = HashedFeatureEncoder(num_buckets=num_buckets)

        # Encode all airports
        print("\nAirport Code -> Bucket Index Mapping:")
        print("-" * 40)
        for airport in airports[:10]:  # Show first 10
            bucket = encoder.hash_feature(airport)
            print(f"{airport:5s} -> Bucket {bucket:3d}")

        # Encode all airports to populate collision stats
        for airport in airports:
            encoder.hash_feature(airport)

        # Test cold start: unseen airport
        print("\n" + "-" * 40)
        print("Cold Start Test (unseen airports):")
        print("-" * 40)
        unseen_airports = ["ZZZ", "ABC", "XYZ"]  # Airports not in training data
        for airport in unseen_airports:
            bucket = encoder.hash_feature(airport)
            print(f"{airport:5s} -> Bucket {bucket:3d} (handled automatically!)")

        # Collision report
        print("\n" + "-" * 40)
        print("Collision Analysis:")
        print("-" * 40)
        report = encoder.get_collision_report()
        print(f"Total buckets: {report['num_buckets']}")
        print(f"Buckets used: {report['buckets_used']}")
        print(f"Buckets with collisions: {report['buckets_with_collisions']}")
        print(f"Collision rate: {report['collision_rate']:.2%}")

        if report['collision_examples']:
            print(f"\nExample collisions:")
            for bucket, codes in report['collision_examples'].items():
                print(f"  Bucket {bucket}: {', '.join(codes)}")

    # Demonstrate encoding
    print("\n" + "=" * 80)
    print("ENCODING DEMONSTRATION")
    print("=" * 80)

    encoder = HashedFeatureEncoder(num_buckets=100)

    # Single encoding
    print("\nSingle airport encoding (JFK):")
    encoded = encoder.encode_single("JFK")
    bucket_idx = encoder.hash_feature("JFK")
    print(f"Bucket index: {bucket_idx}")
    print(f"Vector shape: {encoded.shape}")
    print(f"Non-zero index: {np.argmax(encoded)}")

    # Batch encoding
    print("\nBatch encoding:")
    batch_airports = ["JFK", "LAX", "ORD", "DFW", "ATL"]
    batch_encoded = encoder.encode_batch(batch_airports)
    print(f"Batch size: {len(batch_airports)}")
    print(f"Encoded matrix shape: {batch_encoded.shape}")
    print(f"Matrix sparsity: {np.sum(batch_encoded == 0) / batch_encoded.size:.2%}")


if __name__ == "__main__":
    demonstrate_hashed_features()
