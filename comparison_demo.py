"""
Side-by-side comparison of Hashed Features vs Embeddings
"""

import numpy as np
from hashed_features import HashedFeatureEncoder
from embeddings import AirportEmbeddingModel


def compare_approaches():
    """
    Compare Hashed Features and Embeddings side-by-side.
    """
    print("=" * 80)
    print("HASHED FEATURES vs EMBEDDINGS: COMPREHENSIVE COMPARISON")
    print("=" * 80)
    
    # Setup: 347 airports
    n_airports = 347
    sample_airports = [f"AP{i:03d}" for i in range(n_airports)]
    
    # Configuration
    n_buckets = 100
    embedding_dim = 16
    
    print(f"\nConfiguration:")
    print(f"  - Total Airports: {n_airports}")
    print(f"  - Hashed Features: {n_buckets} buckets")
    print(f"  - Embeddings: {embedding_dim} dimensions")
    
    # Initialize both approaches
    hashed_encoder = HashedFeatureEncoder(n_buckets=n_buckets)
    embedding_model = AirportEmbeddingModel(vocab_size=n_airports, embedding_dim=embedding_dim)
    embedding_model.build_vocabulary(sample_airports)
    
    print("\n" + "=" * 80)
    print("1. DIMENSIONALITY COMPARISON")
    print("=" * 80)
    
    print(f"\n{'Approach':<20} {'Input Dim':<15} {'Output Dim':<15} {'Compression'}")
    print("-" * 80)
    print(f"{'One-Hot (baseline)':<20} {n_airports:<15} {n_airports:<15} {'1.0x'}")
    print(f"{'Hashed Features':<20} {n_airports:<15} {n_buckets:<15} {n_airports/n_buckets:.1f}x")
    print(f"{'Embeddings':<20} {n_airports:<15} {embedding_dim:<15} {n_airports/embedding_dim:.1f}x")
    
    print("\n" + "=" * 80)
    print("2. MEMORY USAGE COMPARISON")
    print("=" * 80)
    
    # Calculate memory for different representations
    one_hot_memory = n_airports * 4  # float32
    hashed_memory = n_buckets * 4
    embedding_memory = embedding_dim * 4
    
    print(f"\nPer-sample memory (float32):")
    print(f"  One-Hot Encoding:  {one_hot_memory:>6} bytes ({one_hot_memory/1024:.2f} KB)")
    print(f"  Hashed Features:   {hashed_memory:>6} bytes ({hashed_memory/1024:.2f} KB)")
    print(f"  Embeddings:        {embedding_memory:>6} bytes ({embedding_memory/1024:.2f} KB)")
    
    print(f"\nMemory savings vs One-Hot:")
    print(f"  Hashed Features:   {one_hot_memory/hashed_memory:.1f}x reduction")
    print(f"  Embeddings:        {one_hot_memory/embedding_memory:.1f}x reduction")
    
    # Model parameters
    print(f"\nModel parameters (embedding/lookup layer only):")
    hashed_params = 0  # No learnable parameters
    embedding_params = n_airports * embedding_dim
    
    print(f"  Hashed Features:   {hashed_params:>8,} (no learning)")
    print(f"  Embeddings:        {embedding_params:>8,} (learned)")
    
    print("\n" + "=" * 80)
    print("3. COLLISION ANALYSIS (Hashed Features)")
    print("=" * 80)
    
    collision_stats = hashed_encoder.analyze_collisions(sample_airports)
    print(f"\nTotal Airports: {collision_stats['total_unique_airports']}")
    print(f"Buckets Used: {collision_stats['total_buckets_used']}")
    print(f"Buckets with Collisions: {collision_stats['buckets_with_collisions']}")
    print(f"Collision Rate: {collision_stats['collision_rate']:.1%}")
    print(f"Max Airports per Bucket: {collision_stats['max_collision_size']}")
    print(f"Avg Airports per Bucket: {collision_stats['avg_airports_per_bucket']:.2f}")
    
    print("\n⚠️  Impact: ~{:.0f}% of airports share buckets with others".format(
        collision_stats['collision_rate'] * 100
    ))
    print("   → Model cannot distinguish between colliding airports")
    print("   → Expected accuracy loss: 5-15%")
    
    print("\n" + "=" * 80)
    print("4. COLD START HANDLING")
    print("=" * 80)
    
    unseen_airports = ['NEW1', 'NEW2', 'NEW3']
    
    print("\nHashed Features:")
    for airport in unseen_airports:
        bucket = hashed_encoder.hash_airport_code(airport)
        print(f"  {airport} → Bucket {bucket} (automatic, no retraining)")
    print("  ✅ Perfect cold start handling")
    
    print("\nEmbeddings:")
    encoded = embedding_model.encode_airports(unseen_airports)
    for airport, idx in zip(unseen_airports, encoded):
        print(f"  {airport} → Index {idx} (<UNK> token)")
    print("  ✅ Good cold start handling (uses <UNK> embedding)")
    
    print("\n" + "=" * 80)
    print("5. RELATIONSHIP LEARNING")
    print("=" * 80)
    
    print("\nHashed Features:")
    print("  ❌ Cannot learn relationships")
    print("  ❌ All buckets are independent")
    print("  ❌ Similar airports may hash to different buckets")
    print("  Example: JFK and EWR (both NYC) → completely independent")
    
    print("\nEmbeddings:")
    print("  ✅ Learns semantic relationships during training")
    print("  ✅ Similar airports → similar embedding vectors")
    print("  ✅ Enables transfer learning")
    print("  Example: JFK and EWR (both NYC) → similar embeddings")
    print("           → Learning about JFK helps with EWR predictions")
    
    print("\n" + "=" * 80)
    print("6. SPARSITY COMPARISON")
    print("=" * 80)
    
    # Generate sample representations
    test_airports = sample_airports[:5]
    
    # One-hot (simulated)
    one_hot_sparsity = (n_airports - 1) / n_airports
    
    # Hashed features
    hashed_one_hot = hashed_encoder.transform_one_hot(test_airports)
    hashed_sparsity = (hashed_one_hot == 0).sum() / hashed_one_hot.size
    
    # Embeddings (dense by definition)
    embedding_sparsity = 0.0
    
    print(f"\n{'Approach':<20} {'Sparsity':<15} {'Non-zero %'}")
    print("-" * 80)
    print(f"{'One-Hot':<20} {one_hot_sparsity:.2%}{'':>7} {(1-one_hot_sparsity):.2%}")
    print(f"{'Hashed Features':<20} {hashed_sparsity:.2%}{'':>7} {(1-hashed_sparsity):.2%}")
    print(f"{'Embeddings':<20} {embedding_sparsity:.2%}{'':>7} {(1-embedding_sparsity):.2%}")
    
    print("\n💡 Lower sparsity = more efficient computation")
    
    print("\n" + "=" * 80)
    print("7. COMPUTATIONAL EFFICIENCY")
    print("=" * 80)
    
    print("\nHashed Features:")
    print("  Encoding: O(1) per sample (hash computation)")
    print("  Training: No additional cost (no parameters)")
    print("  Inference: O(1) lookup")
    print("  ✅ Very fast, minimal overhead")
    
    print("\nEmbeddings:")
    print("  Encoding: O(1) per sample (vocabulary lookup)")
    print("  Training: O(vocab_size × embedding_dim) parameters to learn")
    print("  Inference: O(embedding_dim) lookup + multiplication")
    print("  ⚠️  Requires neural network training")
    
    print("\n" + "=" * 80)
    print("8. WHEN TO USE EACH APPROACH")
    print("=" * 80)
    
    print("\n✅ Use HASHED FEATURES when:")
    print("  • Using traditional ML (Random Forest, XGBoost, Linear Regression)")
    print("  • Limited training data (<10K samples)")
    print("  • Need simple, fast solution")
    print("  • Cold start is critical")
    print("  • Can tolerate 5-15% accuracy loss")
    print("  • Want no vocabulary management")
    
    print("\n✅ Use EMBEDDINGS when:")
    print("  • Using neural networks (deep learning)")
    print("  • Sufficient training data (>50K samples)")
    print("  • Want to capture airport relationships")
    print("  • Need maximum accuracy")
    print("  • Can afford training time")
    print("  • Want to learn semantic patterns")
    
    print("\n" + "=" * 80)
    print("9. HYBRID APPROACH (BEST OF BOTH)")
    print("=" * 80)
    
    print("\nStrategy:")
    print("  1. Identify top 50 airports (most frequent in data)")
    print("  2. Use embeddings for top 50 (sufficient data to learn)")
    print("  3. Use hashed features for remaining 297 (less data)")
    print("  4. Concatenate both representations")
    
    print("\nBenefits:")
    print("  ✅ Learn detailed patterns for major airports")
    print("  ✅ Handle long tail efficiently")
    print("  ✅ Balance accuracy and efficiency")
    print("  ✅ Best of both worlds")
    
    top_n = 50
    remaining = n_airports - top_n
    hybrid_dim = embedding_dim + (remaining // 10)  # Hash remaining to buckets
    
    print(f"\nHybrid Configuration:")
    print(f"  Top {top_n} airports: {embedding_dim}-dim embeddings")
    print(f"  Remaining {remaining} airports: {remaining // 10} hash buckets")
    print(f"  Total dimensions: {hybrid_dim}")
    print(f"  Compression: {n_airports / hybrid_dim:.1f}x")
    
    print("\n" + "=" * 80)
    print("10. SUMMARY SCORECARD")
    print("=" * 80)
    
    print(f"\n{'Criterion':<30} {'Hashed Features':<20} {'Embeddings'}")
    print("-" * 80)
    print(f"{'Dimensionality Reduction':<30} {'⭐⭐⭐ (3.5x)':<20} {'⭐⭐⭐⭐⭐ (21.7x)'}")
    print(f"{'Cold Start Handling':<30} {'⭐⭐⭐⭐⭐ (Perfect)':<20} {'⭐⭐⭐⭐ (Good)'}")
    print(f"{'Relationship Learning':<30} {'❌ (None)':<20} {'⭐⭐⭐⭐⭐ (Excellent)'}")
    print(f"{'Model Accuracy':<30} {'⭐⭐⭐ (Good)':<20} {'⭐⭐⭐⭐⭐ (Excellent)'}")
    print(f"{'Training Simplicity':<30} {'⭐⭐⭐⭐⭐ (No training)':<20} {'⭐⭐⭐ (Needs NN)'}")
    print(f"{'Memory Efficiency':<30} {'⭐⭐⭐⭐ (Good)':<20} {'⭐⭐⭐⭐⭐ (Excellent)'}")
    print(f"{'Computation Speed':<30} {'⭐⭐⭐⭐⭐ (Very fast)':<20} {'⭐⭐⭐⭐ (Fast)'}")
    print(f"{'Data Requirements':<30} {'⭐⭐⭐⭐⭐ (Minimal)':<20} {'⭐⭐⭐ (Moderate)'}")
    print(f"{'Interpretability':<30} {'⭐⭐ (Low)':<20} {'⭐⭐⭐ (Medium)'}")
    
    print("\n" + "=" * 80)
    print("RECOMMENDATION FOR FLIGHT DELAY PREDICTION")
    print("=" * 80)
    
    print("\n🎯 For 347 airports:")
    print("\n  If using Neural Networks + sufficient data (>50K samples):")
    print("    → Use EMBEDDINGS with 16-32 dimensions")
    print("    → Best accuracy and relationship learning")
    
    print("\n  If using Traditional ML or limited data (<10K samples):")
    print("    → Use HASHED FEATURES with 150-200 buckets")
    print("    → Simple, fast, handles cold start perfectly")
    
    print("\n  For optimal results:")
    print("    → Use HYBRID APPROACH")
    print("    → Embeddings for top 50 airports + hashing for rest")
    print("    → Balances accuracy, efficiency, and cold start handling")


if __name__ == "__main__":
    compare_approaches()
