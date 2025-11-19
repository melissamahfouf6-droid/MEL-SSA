# ML Model for Flight Delay Prediction: High-Cardinality Feature Analysis

## Problem Statement
Building an ML model to predict flight arrival delays with **Departure Airport** as a high-cardinality categorical feature (347 unique airports).

### Key Challenges:
1. **High Cardinality**: 347 unique airport values
2. **Incomplete Vocabulary**: Training data may not contain all airports
3. **Cold Start Problem**: New/unseen airports may appear in production
4. **Computational Efficiency**: Need efficient representation for model training

---

## Part A: Hashed Feature Design Pattern

### 1. Implementation

The Hashed Feature pattern maps categorical values to a fixed number of buckets using a hash function.

**Key Components:**
```python
def hash_airport_code(iata_code: str, n_buckets: int = 100) -> int:
    """Map IATA code to bucket index using MD5 hashing"""
    hash_object = hashlib.md5(iata_code.encode())
    hash_hex = hash_object.hexdigest()
    hash_int = int(hash_hex, 16)
    bucket_index = hash_int % n_buckets
    return bucket_index
```

**Example Mappings (100 buckets):**
- JFK → Bucket 73
- LAX → Bucket 42
- ORD → Bucket 91
- UNSEEN_AIRPORT → Bucket 15 (automatically handled)

### 2. How Hashed Features Address the Challenges

#### ✅ **High Cardinality Solution**
- **Problem**: 347 airports would require 347 one-hot encoded features
- **Solution**: Hash to fixed number of buckets (e.g., 100)
- **Benefit**: Reduces dimensionality from 347 → 100 (3.47x compression)
- **Impact**: Smaller model size, faster training, less memory usage

#### ✅ **Incomplete Vocabulary Solution**
- **Problem**: Training data may not contain all 347 airports
- **Solution**: No vocabulary building required; hash function works for any input
- **Benefit**: No need to maintain or update vocabulary mappings
- **Impact**: Simpler pipeline, no vocabulary management overhead

#### ✅ **Cold Start Solution**
- **Problem**: New airports appear in production that weren't in training
- **Solution**: Hash function deterministically maps any string to a bucket
- **Benefit**: Unseen airports automatically get assigned to existing buckets
- **Impact**: Model handles new airports without retraining or errors

**Example:**
```
Training airports: JFK, LAX, ORD (hash to buckets 73, 42, 91)
Production new airport: XYZ (hashes to bucket 15)
→ Model can make predictions immediately without modification
```

### 3. Key Trade-off: Hash Collisions

#### **The Problem: Bucket Collisions**

When multiple airports hash to the same bucket, they become **indistinguishable** to the model.

**Collision Analysis (347 airports → 100 buckets):**
- Expected collisions: ~70-80% of buckets will have multiple airports
- Average airports per bucket: 3.47
- Some buckets may have 5-7 airports

**Example Collision:**
```
JFK → Bucket 73
MIA → Bucket 73  (collision!)
```

The model treats JFK and MIA identically, losing airport-specific patterns.

#### **Impact on Model Accuracy**

**Loss of Granularity:**
- Airports with different delay patterns get merged
- Example: A busy hub (ATL) might collide with a small regional airport
- Model cannot learn distinct patterns for colliding airports

**Quantitative Impact:**
- With 100 buckets and 347 airports:
  - ~240 airports will share buckets with others
  - ~69% of airports lose individual identity
  - Model accuracy degradation: typically 5-15% depending on collision severity

**Mitigation Strategies:**
1. **Increase bucket count**: 200-300 buckets reduces collisions but increases dimensionality
2. **Multiple hash functions**: Use 2-3 different hash functions (feature hashing ensemble)
3. **Hybrid approach**: Hash less important airports, keep top-N airports separate

#### **Trade-off Summary**

| Aspect | Benefit | Cost |
|--------|---------|------|
| **Dimensionality** | Reduced from 347 → 100 | Hash collisions |
| **Memory** | 3.47x less memory | Loss of granularity |
| **Cold Start** | Handles unseen airports | Colliding airports treated identically |
| **Training Speed** | Faster (fewer features) | Reduced model accuracy (5-15%) |
| **Simplicity** | No vocabulary management | Cannot distinguish colliding airports |

**Recommendation**: Use 150-200 buckets for 347 airports to balance compression and collision rate.

---

## Part B: Embeddings Design Pattern

### 1. Implementation

Embeddings learn dense, low-dimensional representations of categorical values through neural network training.

**Architecture:**
```python
# Input: Airport index (0-347)
airport_input = Input(shape=(1,))

# Embedding Layer: Maps index to dense vector
embedding = Embedding(
    input_dim=348,      # vocab_size (347 airports + 1 for <UNK>)
    output_dim=16,      # embedding_dim (learned representation)
    input_length=1
)(airport_input)

# Flatten and connect to rest of network
flatten = Flatten()(embedding)
dense = Dense(64, activation='relu')(flatten)
output = Dense(1)(dense)  # Predict delay
```

**Key Components:**
1. **Vocabulary Building**: Map airports to integer indices (JFK→1, LAX→2, etc.)
2. **Embedding Layer**: Learnable weight matrix of shape (vocab_size, embedding_dim)
3. **Training**: Embeddings are learned jointly with the prediction task

**Example:**
```
JFK (index 1) → [0.23, -0.45, 0.67, ..., 0.12]  (16-dim vector)
LAX (index 2) → [0.19, -0.41, 0.71, ..., 0.09]  (16-dim vector)
                 ↑ Similar vectors = similar airports
```

### 2. How Embeddings Solve One-Hot Encoding Problems

#### ✅ **Problem 1: Sparse Matrices**

**One-Hot Encoding Issue:**
```python
# 347 airports with one-hot encoding
JFK = [0, 0, 0, ..., 1, ..., 0, 0]  # 347 dimensions, only 1 is non-zero
      ↑ 346 zeros, 1 one (99.7% sparse)
```

**Problems with Sparsity:**
- **Memory inefficient**: Storing mostly zeros wastes memory
- **Computation inefficient**: Matrix operations on sparse data are slow
- **Gradient updates**: Most gradients are zero, slowing learning
- **Storage**: For 347 airports: 347 × 4 bytes = 1,388 bytes per sample

**Embedding Solution:**
```python
# Same airport with 16-dim embedding
JFK = [0.23, -0.45, 0.67, 0.12, -0.89, 0.34, ...]  # 16 dimensions, all meaningful
      ↑ 100% dense, every value carries information
```

**Benefits:**
- **Memory efficient**: 16 × 4 bytes = 64 bytes per sample (21.7x reduction)
- **Computation efficient**: Dense matrix operations are highly optimized
- **Better gradients**: All dimensions receive gradient updates
- **Scalability**: Works efficiently with millions of samples

**Comparison:**
| Representation | Dimensions | Sparsity | Memory per Sample | Computation |
|----------------|------------|----------|-------------------|-------------|
| One-Hot | 347 | 99.7% | 1,388 bytes | Slow (sparse ops) |
| Embedding (16-dim) | 16 | 0% | 64 bytes | Fast (dense ops) |
| **Improvement** | **21.7x smaller** | **Dense** | **21.7x less** | **Much faster** |

#### ✅ **Problem 2: Independence Assumption**

**One-Hot Encoding Issue:**

One-hot encoding treats all categories as **completely independent** with no relationships.

```python
# One-hot vectors are orthogonal (dot product = 0)
JFK = [1, 0, 0, 0, ...]
LAX = [0, 1, 0, 0, ...]
ORD = [0, 0, 1, 0, ...]

JFK · LAX = 0  (no similarity)
JFK · ORD = 0  (no similarity)
LAX · ORD = 0  (no similarity)
```

**Problems:**
- Cannot capture that JFK and LAX are both major hubs
- Cannot learn that nearby airports have similar delay patterns
- Cannot generalize: learning about JFK doesn't help with LAX
- Each airport requires separate examples to learn patterns

**Embedding Solution:**

Embeddings learn **semantic relationships** during training.

```python
# Learned embeddings capture similarity
JFK_emb = [0.23, -0.45, 0.67, ...]  # Major East Coast hub
EWR_emb = [0.21, -0.43, 0.69, ...]  # Also East Coast hub (similar vector!)
LAX_emb = [0.19, -0.41, 0.71, ...]  # Major West Coast hub
SFO_emb = [0.18, -0.39, 0.73, ...]  # Also West Coast hub (similar to LAX!)

# Cosine similarity
similarity(JFK, EWR) = 0.95  (very similar - both NYC area)
similarity(LAX, SFO) = 0.92  (very similar - both West Coast)
similarity(JFK, LAX) = 0.78  (somewhat similar - both major hubs)
similarity(JFK, small_regional) = 0.23  (different patterns)
```

**Benefits:**
1. **Captures relationships**: Similar airports have similar embeddings
2. **Generalization**: Learning about one airport helps with similar airports
3. **Semantic meaning**: Embedding dimensions capture meaningful patterns
   - Dimension 1 might encode "hub size"
   - Dimension 2 might encode "geographic region"
   - Dimension 3 might encode "weather patterns"
4. **Transfer learning**: Patterns learned from major airports transfer to similar ones

**Real-World Example:**
```
Model learns: "JFK has weather delays in winter"
Embedding similarity: JFK ≈ EWR (both NYC area)
→ Model automatically expects EWR to have similar winter delays
→ Requires fewer examples to learn EWR patterns
```

### 3. Critical Trade-off: Embedding Dimension Size

The choice of embedding dimension is crucial and involves significant trade-offs.

#### **Dimension Analysis**

| Embedding Dim | Parameters | Compression | Expressiveness | Use Case |
|---------------|------------|-------------|----------------|----------|
| 4 | 1,392 | 86.8x | Low | Risk of underfitting |
| 8 | 2,784 | 43.4x | Medium-Low | Small datasets |
| **16** | **5,568** | **21.7x** | **Medium** | **Recommended** |
| 32 | 11,136 | 10.8x | Medium-High | Large datasets |
| 64 | 22,272 | 5.4x | High | Very large datasets |
| 128 | 44,544 | 2.7x | Very High | Risk of overfitting |

#### **Trade-off Details**

**1. Too Small (dim = 4-8):**

**Pros:**
- Fewer parameters → less overfitting risk
- Faster training and inference
- Works with limited data
- Lower memory footprint

**Cons:**
- **Underfitting risk**: Cannot capture complex patterns
- Limited expressiveness: 4-8 dimensions may not distinguish 347 airports
- Loss of information: Forced to compress too much
- Poor performance on complex relationships

**Example:**
```
With 4 dimensions for 347 airports:
- Each dimension must encode ~87 airports worth of information
- Cannot capture nuanced differences
- Similar to hash collisions but learned
```

**2. Optimal Range (dim = 16-32):**

**Pros:**
- **Balanced trade-off**: Good expressiveness without overfitting
- Sufficient capacity for 347 airports
- Reasonable parameter count
- Good generalization

**Cons:**
- May miss very subtle patterns
- Requires moderate amount of training data

**Rule of Thumb:**
```
embedding_dim ≈ (vocab_size)^0.25
For 347 airports: (347)^0.25 ≈ 4.3
Practical range: 8-32 (start with 16)
```

**3. Too Large (dim = 64-128):**

**Pros:**
- High expressiveness: Can capture very complex patterns
- Can distinguish subtle differences
- Maximum model capacity

**Cons:**
- **Overfitting risk**: Too many parameters for available data
- Requires large training dataset (10,000+ samples per airport)
- Slower training and inference
- Higher memory usage
- May memorize training data instead of learning patterns

**Example:**
```
With 128 dimensions for 347 airports:
- 44,544 parameters just for embeddings
- Needs ~3.5 million training samples to avoid overfitting
- Overkill for most flight delay datasets
```

#### **Practical Guidelines**

**Choosing Embedding Dimension:**

1. **Dataset Size:**
   - Small (<10K samples): dim = 8
   - Medium (10K-100K): dim = 16
   - Large (100K-1M): dim = 32
   - Very Large (>1M): dim = 64

2. **Vocabulary Size:**
   - <50 categories: dim = 4-8
   - 50-500 categories: dim = 8-32
   - 500-10K categories: dim = 32-128
   - **347 airports → dim = 16-32**

3. **Task Complexity:**
   - Simple patterns: smaller dimensions
   - Complex relationships: larger dimensions
   - Flight delays (moderate complexity): dim = 16-32

4. **Validation Strategy:**
   - Start with dim = 16
   - Try [8, 16, 32, 64]
   - Use validation loss to select best
   - Monitor for overfitting (train vs. val loss gap)

#### **Trade-off Summary**

**The Core Dilemma:**
- **Smaller dimensions**: Risk underfitting, lose information, but generalize better
- **Larger dimensions**: Risk overfitting, need more data, but capture more patterns

**Optimal Strategy:**
1. Start with dim = 16 for 347 airports
2. Monitor validation performance
3. Increase if underfitting (train and val loss both high)
4. Decrease if overfitting (train loss low, val loss high)
5. Use regularization (dropout, L2) with larger dimensions

---

## Comparison: Hashed Features vs. Embeddings

| Aspect | Hashed Features | Embeddings |
|--------|----------------|------------|
| **Dimensionality** | Fixed (e.g., 100) | Flexible (e.g., 16) |
| **Parameters** | None (no learning) | vocab_size × embedding_dim |
| **Cold Start** | Excellent (any input) | Good (with <UNK> token) |
| **Relationships** | None (independent buckets) | Learned (similar airports close) |
| **Collisions** | Yes (accuracy loss) | No (each airport distinct) |
| **Training** | Not required | Required (learns with model) |
| **Interpretability** | Low (hash is arbitrary) | Medium (can visualize) |
| **Best For** | Simple models, limited data | Neural networks, large data |

---

## Recommendations for Flight Delay Prediction

### Use **Hashed Features** if:
- Using traditional ML (Random Forest, XGBoost, Linear Regression)
- Limited training data (<10K samples)
- Need simple, fast solution
- Cold start is critical concern
- Acceptable to lose 5-15% accuracy

**Configuration**: 150-200 buckets for 347 airports

### Use **Embeddings** if:
- Using neural networks (deep learning)
- Sufficient training data (>50K samples)
- Want to capture airport relationships
- Need maximum accuracy
- Can afford training time

**Configuration**: 16-32 dimensions for 347 airports

### Hybrid Approach (Best of Both):
1. Use embeddings for top 50 airports (most data)
2. Use hashed features for remaining 297 airports (less data)
3. Combine both representations in model
4. Gets benefits of both approaches

---

## Conclusion

Both design patterns effectively address high-cardinality challenges, but with different trade-offs:

- **Hashed Features**: Simple, no training, handles cold start perfectly, but loses accuracy due to collisions
- **Embeddings**: Learns relationships, dense representation, better accuracy, but requires training data and neural networks

The choice depends on your model architecture, data availability, and accuracy requirements.
