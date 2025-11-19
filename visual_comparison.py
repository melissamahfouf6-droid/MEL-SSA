"""
Visual Comparison of Approaches
================================

This script provides text-based visualizations comparing the two approaches.
"""


def print_hashing_visualization():
    """Visualize how hashing works."""
    print("=" * 80)
    print("HASHED FEATURES VISUALIZATION")
    print("=" * 80)

    print("\n1. HIGH CARDINALITY → FIXED BUCKETS")
    print("-" * 80)
    print("""
    347 Airports                  Hash Function            100 Buckets
    ────────────                  ─────────────            ───────────

    JFK ──────┐
    EWR ──────┼──── hash() ────────────────────────────→  Bucket 47
    LGA ──────┘

    LAX ──────┐
    SAN ──────┼──── hash() ────────────────────────────→  Bucket 33
    BUR ──────┘                                           (COLLISION!)

    ORD ────────── hash() ────────────────────────────→  Bucket 41

    ...more...                                           ...more...

    ZZZ* ──────── hash() ────────────────────────────→  Bucket 98
    (unseen!)                                            (auto-handled!)

    * Cold start: New airport not in training data
    """)

    print("\n2. ONE-HOT ENCODING OF BUCKETS")
    print("-" * 80)
    print("""
    After hashing, encode bucket index as one-hot vector:

    JFK → Bucket 47 → [0, 0, 0, ..., 1, ..., 0]  (100 dimensions)
                                    ↑
                                position 47

    Model Input: 100-dimensional sparse vector (99% zeros)
    """)

    print("\n3. COLLISION EXAMPLE")
    print("-" * 80)
    print("""
    Problem: Multiple airports in same bucket

    LAX (major hub, CA)  ─┐
                          ├──→ Bucket 33 → [0,0,...,1,...,0]
    SAN (regional, CA)   ─┘                      ↑
                                             same vector!

    Impact: Model cannot distinguish LAX from SAN
           - LAX: 20% average delay
           - SAN: 8% average delay
           - Model learns: ~14% (averaged)
           - Accuracy loss for both airports!
    """)


def print_embedding_visualization():
    """Visualize how embeddings work."""
    print("\n" + "=" * 80)
    print("EMBEDDINGS VISUALIZATION")
    print("=" * 80)

    print("\n1. VOCABULARY → EMBEDDING MATRIX")
    print("-" * 80)
    print("""
    Step 1: Build Vocabulary          Step 2: Initialize Embeddings
    ───────────────────────           ──────────────────────────────

    Airport  → Index                  Index → 16-D Vector (learned)
    ─────────  ─────                  ───── → ──────────────────────
    <UNKNOWN> →  0                      0   → [0.02, -0.13, ..., 0.08]
    JFK       →  1                      1   → [0.42, -0.31, ..., 0.15]
    LAX       →  2                      2   → [-0.21, 0.44, ..., -0.32]
    ORD       →  3                      3   → [0.38, -0.28, ..., 0.18]
    ...       → ...                    ...  → ...
    ORD       → 347                    347  → [-0.15, 0.22, ..., -0.05]

    Embedding Matrix Shape: (348, 16)
    Total Parameters: 5,568 (learned during training)
    """)

    print("\n2. DENSE REPRESENTATION")
    print("-" * 80)
    print("""
    One-Hot (347-D, sparse):
    JFK → [0, 0, 0, ..., 1, ..., 0, 0, 0]
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^  346 zeros, 1 one (99.7% sparse)

    Embedding (16-D, dense):
    JFK → [0.42, -0.31, 0.15, 0.08, -0.12, 0.25, -0.18, 0.33,
           0.05, -0.22, 0.11, 0.19, -0.08, 0.14, 0.27, -0.16]
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
           All values meaningful (0% sparse)

    Memory: 347 → 16 = 95.4% reduction per sample!
    """)

    print("\n3. LEARNED RELATIONSHIPS")
    print("-" * 80)
    print("""
    One-Hot Encoding: All airports equidistant
    ──────────────────────────────────────────

    distance(JFK, LAX) = distance(JFK, EWR) = √2
    (Cannot leverage similarities!)


    Embeddings: Similar airports have similar vectors
    ──────────────────────────────────────────────────

    NYC Area Airports (East Coast, similar weather):
    JFK → [0.42, -0.31, 0.15, ...]  ─┐
    EWR → [0.38, -0.29, 0.18, ...]   ├─ distance ≈ 0.3 (CLOSE!)
    LGA → [0.41, -0.33, 0.16, ...]  ─┘

    West Coast (different timezone, weather):
    LAX → [-0.21, 0.44, -0.32, ...]  ── distance ≈ 1.8 (FAR!)

    Model learns: East coast airports behave similarly!
    """)

    print("\n4. EMBEDDING DIMENSIONS CAPTURE FEATURES")
    print("-" * 80)
    print("""
    After training, dimensions might represent:

    Dimension  Captures           Example Values
    ─────────  ────────           ──────────────
    dim[0]     Airport size       JFK: 0.42  (large hub)
                                  SAN: -0.31 (regional)

    dim[1]     Latitude           JFK: -0.31 (north)
                                  MIA: 0.44  (south)

    dim[2]     Timezone           LAX: -0.32 (PST)
                                  JFK: 0.15  (EST)

    dim[3]     Hub status         ATL: 0.38  (major hub)
                                  small: -0.22 (regional)

    dim[4-15]  Complex patterns   (non-linear combinations)

    These are LEARNED automatically from data!
    The model discovers these patterns during training!
    """)


def print_tradeoff_comparison():
    """Visualize the key trade-offs."""
    print("\n" + "=" * 80)
    print("KEY TRADE-OFFS COMPARISON")
    print("=" * 80)

    print("\n1. HASHED FEATURES: BUCKET SIZE TRADE-OFF")
    print("-" * 80)
    print("""
    Too Few Buckets (50):        Optimal (100-150):       Too Many (300):
    ──────────────────────       ──────────────────       ──────────────

    Dimensions:   50             Dimensions:  100         Dimensions:  300
    Collisions:   HIGH (50%)     Collisions:  MED (10%)   Collisions:  LOW (2%)
    Accuracy:     LOW            Accuracy:    GOOD        Accuracy:    BETTER
    Memory:       BEST           Memory:      GOOD        Memory:      WORSE

         ✗ High info loss              ✓ Balanced              ⚠ Approaching
         ✗ Poor accuracy               ✓ Good accuracy           original size
         ✓ Very compact                ✓ Reasonable size       ✓ Best accuracy
    """)

    print("\n2. EMBEDDINGS: DIMENSION SIZE TRADE-OFF")
    print("-" * 80)
    print("""
    Too Small (4-D):             Optimal (16-32-D):       Too Large (128-D):
    ────────────────             ──────────────────       ──────────────────

    Parameters:  1,392           Parameters:  5,568       Parameters:  44,544
    Capacity:    TOO LOW         Capacity:    GOOD        Capacity:    TOO HIGH
    Fitting:     UNDER           Fitting:     JUST RIGHT  Fitting:     OVER
    Training:    FAST            Training:    MEDIUM      Training:    SLOW

    ✗ Can't capture             ✓ Captures key          ✗ Memorizes noise
      relationships               relationships          ✗ Needs more data
    ✗ Underfitting              ✓ Good generalization   ✗ Overfitting
    ✓ Few parameters            ✓ Balanced parameters   ⚠ Too many params

    Accuracy:    72%            Accuracy:    85%         Accuracy:    86%
                                                         (diminishing returns!)
    """)


def print_decision_tree():
    """Print decision tree for choosing approach."""
    print("\n" + "=" * 80)
    print("DECISION GUIDE: WHICH APPROACH TO USE?")
    print("=" * 80)

    print("""
    START
      |
      └─→ What model type?
            |
            ├─→ Traditional ML (Random Forest, XGBoost, etc.)
            |     |
            |     └─→ USE HASHED FEATURES
            |           ✓ No embedding layer support
            |           ✓ Simple, fast, effective
            |
            └─→ Neural Network
                  |
                  └─→ How much training data?
                        |
                        ├─→ Small (< 50K samples)
                        |     |
                        |     └─→ USE HASHED FEATURES or Small Embeddings (dim=8)
                        |           ✓ Insufficient data for large embeddings
                        |           ✓ Risk of overfitting with embeddings
                        |
                        └─→ Large (> 50K samples)
                              |
                              └─→ Is vocabulary stable?
                                    |
                                    ├─→ No (constantly changing)
                                    |     |
                                    |     └─→ USE HASHED FEATURES
                                    |           ✓ No retraining needed
                                    |           ✓ Handles new airports
                                    |
                                    └─→ Yes (mostly fixed)
                                          |
                                          └─→ USE EMBEDDINGS (dim=16-32)
                                                ✓ Best accuracy
                                                ✓ Captures relationships
                                                ✓ Worth the complexity

    HYBRID APPROACH:
    ────────────────
    Use BOTH! Embeddings for frequent airports, hashing for rare/new ones.
    """)


def print_practical_example():
    """Print a practical example."""
    print("\n" + "=" * 80)
    print("PRACTICAL EXAMPLE: FLIGHT DELAY PREDICTION")
    print("=" * 80)

    print("""
    Scenario: Predict arrival delay for flights from 347 US airports
    Training Data: 1 million flight records
    Features: Departure airport, time, airline, weather, etc.

    ┌─────────────────────────────────────────────────────────────────┐
    │  APPROACH 1: HASHED FEATURES (with XGBoost)                    │
    └─────────────────────────────────────────────────────────────────┘

    Implementation:
    ───────────────
    1. Hash airport code to 100 buckets
    2. One-hot encode bucket (100-D vector)
    3. Combine with other features
    4. Train XGBoost model

    Results:
    ────────
    • Training time: 5 minutes
    • Model size: 50 MB
    • Accuracy (MAE): 18.5 minutes
    • Cold start: ✓ Automatic
    • New airport: Works immediately!

    Trade-off:
    ──────────
    • ~10% collision rate
    • Some airports treated identically
    • Accuracy slightly reduced

    ┌─────────────────────────────────────────────────────────────────┐
    │  APPROACH 2: EMBEDDINGS (with Neural Network)                  │
    └─────────────────────────────────────────────────────────────────┘

    Implementation:
    ───────────────
    1. Build vocabulary (348 airports including <UNKNOWN>)
    2. Embedding layer: 348 → 16-D
    3. Neural network: predict delay
    4. Train end-to-end

    Results:
    ────────
    • Training time: 20 minutes
    • Model size: 25 MB
    • Accuracy (MAE): 15.2 minutes  (←── BETTER!)
    • Cold start: ⚠ Needs <UNKNOWN> token
    • New airport: Uses generic embedding

    Benefits:
    ─────────
    • Learned: NYC airports similar
    • Learned: Hubs have different patterns
    • Better accuracy overall

    ┌─────────────────────────────────────────────────────────────────┐
    │  COMPARISON                                                     │
    └─────────────────────────────────────────────────────────────────┘

                        Hashed Features    Embeddings
                        ───────────────    ──────────
    Training Time       5 min              20 min
    Accuracy (MAE)      18.5 min           15.2 min    ← 17% better!
    Model Size          50 MB              25 MB
    Cold Start          Excellent          Good
    Interpretability    Medium             Low
    Retraining Needed   Never              When vocab grows

    WINNER: Embeddings (if you have the data and resources!)
    """)


if __name__ == "__main__":
    print_hashing_visualization()
    print_embedding_visualization()
    print_tradeoff_comparison()
    print_decision_tree()
    print_practical_example()

    print("\n" + "=" * 80)
    print("END OF VISUAL COMPARISON")
    print("=" * 80)
    print("\nFor detailed analysis, see: analysis_report.md")
