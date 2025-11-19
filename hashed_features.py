"""
Hashed Feature Design Pattern Implementation
For handling high-cardinality categorical feature: Departure Airport
"""

import hashlib
import numpy as np
from typing import List, Dict
import pandas as pd


class HashedFeatureEncoder:
    """
    Implements the Hashed Feature design pattern for categorical variables.
    Maps high-cardinality categorical values to fixed-size buckets using hashing.
    """
    
    def __init__(self, n_buckets: int = 100):
        """
        Initialize the hashed feature encoder.
        
        Args:
            n_buckets: Number of hash buckets (default: 100)
        """
        self.n_buckets = n_buckets
        self.collision_stats = {}
    
    def hash_airport_code(self, iata_code: str) -> int:
        """
        Hash an IATA airport code to a bucket index.
        
        Args:
            iata_code: 3-letter IATA airport code (e.g., 'JFK', 'LAX')
        
        Returns:
            bucket_index: Integer between 0 and n_buckets-1
        """
        # Convert to uppercase and strip whitespace
        iata_code = str(iata_code).upper().strip()
        
        # Use MD5 hash for consistent mapping
        hash_object = hashlib.md5(iata_code.encode())
        hash_hex = hash_object.hexdigest()
        
        # Convert hex to integer and mod by number of buckets
        hash_int = int(hash_hex, 16)
        bucket_index = hash_int % self.n_buckets
        
        return bucket_index
    
    def transform(self, airport_codes: List[str]) -> np.ndarray:
        """
        Transform a list of airport codes to bucket indices.
        
        Args:
            airport_codes: List of IATA airport codes
        
        Returns:
            bucket_indices: Array of bucket indices
        """
        return np.array([self.hash_airport_code(code) for code in airport_codes])
    
    def transform_one_hot(self, airport_codes: List[str]) -> np.ndarray:
        """
        Transform airport codes to one-hot encoded buckets.
        
        Args:
            airport_codes: List of IATA airport codes
        
        Returns:
            one_hot_matrix: One-hot encoded matrix of shape (n_samples, n_buckets)
        """
        bucket_indices = self.transform(airport_codes)
        n_samples = len(bucket_indices)
        
        # Create one-hot encoded matrix
        one_hot = np.zeros((n_samples, self.n_buckets))
        one_hot[np.arange(n_samples), bucket_indices] = 1
        
        return one_hot
    
    def analyze_collisions(self, airport_codes: List[str]) -> Dict:
        """
        Analyze hash collisions for a given set of airport codes.
        
        Args:
            airport_codes: List of unique IATA airport codes
        
        Returns:
            collision_stats: Dictionary with collision statistics
        """
        unique_codes = list(set(airport_codes))
        bucket_mapping = {}
        
        # Map each airport to its bucket
        for code in unique_codes:
            bucket = self.hash_airport_code(code)
            if bucket not in bucket_mapping:
                bucket_mapping[bucket] = []
            bucket_mapping[bucket].append(code)
        
        # Calculate collision statistics
        collisions = {k: v for k, v in bucket_mapping.items() if len(v) > 1}
        total_airports = len(unique_codes)
        airports_in_collisions = sum(len(v) for v in collisions.values())
        collision_rate = airports_in_collisions / total_airports if total_airports > 0 else 0
        
        stats = {
            'total_unique_airports': total_airports,
            'total_buckets_used': len(bucket_mapping),
            'buckets_with_collisions': len(collisions),
            'airports_affected_by_collisions': airports_in_collisions,
            'collision_rate': collision_rate,
            'max_collision_size': max(len(v) for v in bucket_mapping.values()),
            'avg_airports_per_bucket': total_airports / len(bucket_mapping),
            'collision_examples': dict(list(collisions.items())[:5])  # Show first 5
        }
        
        return stats


def demonstrate_hashed_features():
    """
    Demonstrate the Hashed Feature pattern with example airport codes.
    """
    print("=" * 80)
    print("HASHED FEATURE DESIGN PATTERN DEMONSTRATION")
    print("=" * 80)
    
    # Sample airport codes (including some major US airports)
    sample_airports = [
        'JFK', 'LAX', 'ORD', 'DFW', 'DEN', 'ATL', 'SFO', 'SEA', 'LAS', 'MCO',
        'EWR', 'CLT', 'PHX', 'IAH', 'MIA', 'BOS', 'MSP', 'DTW', 'PHL', 'LGA',
        'FLL', 'BWI', 'DCA', 'MDW', 'SAN', 'TPA', 'PDX', 'STL', 'HNL', 'AUS'
    ]
    
    # Initialize encoder with 100 buckets
    encoder = HashedFeatureEncoder(n_buckets=100)
    
    print("\n1. BASIC HASHING EXAMPLES:")
    print("-" * 80)
    for airport in sample_airports[:10]:
        bucket = encoder.hash_airport_code(airport)
        print(f"Airport: {airport:5s} -> Bucket: {bucket:3d}")
    
    print("\n2. HANDLING NEW/UNSEEN AIRPORTS (Cold Start):")
    print("-" * 80)
    unseen_airports = ['XYZ', 'ABC', 'NEW']
    for airport in unseen_airports:
        bucket = encoder.hash_airport_code(airport)
        print(f"Unseen Airport: {airport:5s} -> Bucket: {bucket:3d}")
    
    print("\n3. CONSISTENCY CHECK (Same input -> Same bucket):")
    print("-" * 80)
    test_airport = 'JFK'
    for i in range(3):
        bucket = encoder.hash_airport_code(test_airport)
        print(f"Iteration {i+1}: {test_airport} -> Bucket: {bucket}")
    
    print("\n4. COLLISION ANALYSIS:")
    print("-" * 80)
    # Simulate 347 airports
    simulated_airports = [f"AP{i:03d}" for i in range(347)]
    stats = encoder.analyze_collisions(simulated_airports)
    
    print(f"Total Unique Airports: {stats['total_unique_airports']}")
    print(f"Total Buckets Used: {stats['total_buckets_used']}")
    print(f"Buckets with Collisions: {stats['buckets_with_collisions']}")
    print(f"Airports Affected by Collisions: {stats['airports_affected_by_collisions']}")
    print(f"Collision Rate: {stats['collision_rate']:.2%}")
    print(f"Max Airports in Single Bucket: {stats['max_collision_size']}")
    print(f"Avg Airports per Bucket: {stats['avg_airports_per_bucket']:.2f}")
    
    print("\n5. ONE-HOT ENCODED OUTPUT EXAMPLE:")
    print("-" * 80)
    test_codes = ['JFK', 'LAX', 'ORD']
    one_hot = encoder.transform_one_hot(test_codes)
    print(f"Shape: {one_hot.shape} (samples x buckets)")
    print(f"First sample (JFK): Bucket {np.argmax(one_hot[0])} is active")
    print(f"Sparsity: {(one_hot == 0).sum() / one_hot.size:.2%} zeros")


if __name__ == "__main__":
    demonstrate_hashed_features()
