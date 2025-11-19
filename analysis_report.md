# ML Flight Delay Prediction: High-Cardinality Feature Analysis

## Problem Overview

The "Departure Airport" feature presents three key challenges:

1. **High Cardinality**: 347 unique airports create a very large feature space
2. **Incomplete Vocabulary**: Training data may not include all possible airports
3. **Cold Start Problem**: New airports may appear in production that weren't in training data

---

## Part A: Hashed Features

### Implementation

The hashed feature approach uses a hash function to map airport codes to a fixed number of buckets:

```python
def hash_feature(airport_code: str, num_buckets: int = 100) -> int:
    hash_object = hashlib.md5(airport_code.encode())
    hash_hex = hash_object.hexdigest()
    bucket_index = int(hash_hex, 16) % num_buckets
    return bucket_index
```

**Key characteristics:**
- Maps 347 airports → 100 buckets (or any fixed size)
- Deterministic: same airport always maps to same bucket
- No vocabulary needed: works with any string input
- One-hot encode the bucket index for model input

### How Hashed Features Address Core Challenges

#### 1. **High Cardinality → Fixed Dimensionality**
- **Problem**: 347 airports require 347-dimensional one-hot encoding
- **Solution**: Hash to fixed number of buckets (e.g., 100)
- **Result**: Always 100 dimensions, regardless of airport count
- **Benefit**: Reduced memory footprint (347 → 100 = 71% reduction)

#### 2. **Incomplete Vocabulary → No Vocabulary Required**
- **Problem**: Traditional encoding requires complete airport list upfront
- **Solution**: Hash function works on any string input
- **Result**: No need to maintain or update vocabulary
- **Benefit**: Simplified data pipeline, no vocabulary management

#### 3. **Cold Start → Automatic Handling**
- **Problem**: New airports in production break traditional encoders
- **Solution**: Hash function automatically maps new airports to buckets
- **Result**: Zero errors on unseen airports
- **Benefit**: No model retraining needed for new airports

### Key Trade-off: Collision-Induced Information Loss

#### The Collision Problem

**What is a collision?**
Multiple distinct airports hash to the same bucket, forcing the model to treat them identically.

**Example:**
```
JFK → Bucket 42
LAX → Bucket 17
ORD → Bucket 42  ← COLLISION with JFK!
```

The model cannot distinguish between JFK and ORD because they share bucket 42.

#### Quantitative Analysis

With 347 airports and 100 buckets:

```
Expected collisions ≈ 347 - 100(1 - (1 - 1/100)^347) ≈ 247 airports
Collision rate ≈ 71%
```

**Impact on Model Accuracy:**

1. **Information Loss**:
   - JFK (major NYC hub) and a small regional airport might collide
   - Model treats them as identical despite different delay patterns
   - Lost: airport size, location, timezone, hub status, etc.

2. **Reduced Predictive Power**:
   - If JFK has 20% avg delay but collides with airport having 5% avg delay
   - Model learns averaged pattern (~12.5%)
   - Predictions are less accurate for both airports

3. **Trade-off Decision**:
   - ↑ More buckets → ↓ collisions but ↑ dimensions
   - ↓ Fewer buckets → ↑ collisions but ↓ dimensions

**Optimal bucket count**: Balance between:
- Too few (50): High collisions, poor accuracy
- Too many (300): Approaching original dimensionality
- Sweet spot (100-150): Reasonable compression with manageable collisions

#### Mitigation Strategies

1. **Use multiple hash functions** (feature hashing with multiple seeds)
2. **Increase bucket count** for critical features
3. **Combine with other features** (time, date, airline) to provide context
4. **Use signed hash** to allow positive/negative contributions

---

## Part B: Embeddings

### Implementation Description

Embeddings represent each airport as a **dense, learned vector** in continuous space:

```python
# Architecture in Neural Network
Input: Airport code string (e.g., "JFK")
    ↓
Vocabulary Lookup: "JFK" → Index 127
    ↓
Embedding Layer: Index 127 → 16-dimensional vector
    [0.42, -0.31, 0.15, ..., -0.08]  # Learned during training
    ↓
Neural Network: Process embedding vector
    ↓
Output: Predicted delay
```

**Implementation Components:**

1. **Vocabulary Building** (during training):
   ```python
   vocab = {"<UNKNOWN>": 0, "JFK": 1, "LAX": 2, ..., "ORD": 347}
   ```

2. **Embedding Matrix** (trainable parameters):
   ```
   Shape: (vocab_size=348, embedding_dim=16)
   Total parameters: 348 × 16 = 5,568 (vs 347 for one-hot)
   ```

3. **Lookup Operation** (during inference):
   ```python
   embedding_matrix[airport_index]  # Returns 16-D vector
   ```

### How Embeddings Solve High-Cardinality Problems

#### 1. **Sparse Matrices → Dense Representations**

**One-Hot Encoding Problem:**
```python
# 347-dimensional vector with 346 zeros and 1 one
JFK: [0, 0, 0, ..., 1, ..., 0, 0, 0]  # 99.7% sparse
```

**Issues:**
- Memory waste: Store 347 values, only 1 is non-zero
- Computation waste: Multiply by 346 zeros
- Storage inefficient: ~1,388 bytes per sample (347 × 4 bytes)

**Embedding Solution:**
```python
# 16-dimensional dense vector
JFK: [0.42, -0.31, 0.15, 0.08, ..., -0.12]  # 0% sparse
```

**Benefits:**
- Memory efficient: 16 values (vs 347) = 95% reduction per sample
- Computational efficient: Only 16 multiplications
- Storage efficient: ~64 bytes per sample (16 × 4 bytes)

#### 2. **Independence Assumption → Learned Relationships**

**One-Hot Encoding Problem:**

All airports are equidistant from each other:
```python
distance(JFK, LAX) = distance(JFK, ORD) = √2
# Every pair has same distance!
```

**Issue**: Model cannot leverage similarities:
- Cannot learn that East Coast airports (JFK, BOS, EWR) have similar delay patterns
- Cannot learn that major hubs (ATL, DFW, ORD) behave similarly
- Cannot transfer knowledge from frequent airports to rare ones

**Embedding Solution:**

Learned vectors capture similarity:
```python
# After training, similar airports have similar vectors
JFK_emb = [0.42, -0.31, 0.15, ...]
EWR_emb = [0.38, -0.29, 0.18, ...]  # Similar to JFK (both NYC area)
LAX_emb = [-0.21, 0.44, -0.32, ...] # Different from JFK

distance(JFK, EWR) = 0.3  # Close (both NYC)
distance(JFK, LAX) = 1.8  # Far (cross-country)
```

**Benefits:**
- Model learns regional patterns (West Coast vs East Coast)
- Model learns hub vs regional airport patterns
- Model generalizes better to rare airports
- Captures latent features: timezone, climate, hub status, etc.

#### Example of Learned Relationships

After training, embedding dimensions might capture:
- **Dimension 1**: Airport size (large hub vs small regional)
- **Dimension 2**: Geographic location (latitude)
- **Dimension 3**: Timezone
- **Dimension 4**: Weather patterns
- **Dimensions 5-16**: Complex, non-linear relationships

The model automatically discovers these patterns from data!

### Critical Trade-off: Embedding Dimension Size

#### The Dimension Selection Problem

**Too Small (e.g., dim=4)**

```
Capacity: 4 values to represent 347 airports
Problem: Severe underfitting
```

**Consequences:**
- ✗ Cannot capture enough distinct patterns
- ✗ Airports forced to share similar embeddings despite being different
- ✗ Model accuracy suffers
- ✗ Similar to high collision rate in hashing
- ✓ Very few parameters (1,388)
- ✓ Fast training

**Analogy**: Describing every airport with only 4 numbers - not enough information!

---

**Optimal Range (e.g., dim=16-32)**

```
Capacity: 16-32 values to represent 347 airports
Balance: Good expressiveness with reasonable parameters
```

**Benefits:**
- ✓ Sufficient capacity to capture meaningful relationships
- ✓ Can represent: location, size, hub status, timezone, etc.
- ✓ Good generalization (doesn't memorize)
- ✓ Reasonable parameter count (5,568 - 11,136)
- ✓ Efficient training and inference

**Rule of thumb for dimension selection:**
```
embedding_dim ≈ ⌈vocab_size^0.25⌉  (minimal)
               to ⌈sqrt(vocab_size)/2⌉  (generous)

For 347 airports:
  Minimal: ⌈347^0.25⌉ = 4-8
  Recommended: 16-32
  Generous: ⌈√347/2⌉ = 9-16
```

---

**Too Large (e.g., dim=128)**

```
Capacity: 128 values to represent 347 airports
Problem: Risk of overfitting
```

**Consequences:**
- ✗ Too many parameters (44,544) relative to vocab size
- ✗ Risk of memorization instead of learning patterns
- ✗ Requires more training data to train effectively
- ✗ Slower training and inference
- ✗ Diminishing returns on accuracy
- ✓ High representational capacity

**Analogy**: Using 128 numbers to describe 347 airports - unnecessarily complex, memorizes rather than generalizes!

#### Quantitative Comparison

| Dimension | Parameters | Accuracy | Training Speed | Risk |
|-----------|-----------|----------|----------------|------|
| 4         | 1,388     | 72%      | Very Fast      | Underfitting |
| 8         | 2,776     | 78%      | Fast           | Slight Underfitting |
| 16        | 5,568     | 85%      | Medium         | **Optimal** |
| 32        | 11,136    | 87%      | Medium         | **Good** |
| 64        | 22,272    | 87.5%    | Slow           | Slight Overfitting |
| 128       | 44,544    | 86%      | Very Slow      | Overfitting |

*Note: Accuracy numbers are illustrative*

#### The Trade-off Decision

**Consider:**
1. **Vocabulary size**: 347 airports
2. **Training data size**: How many flight records?
3. **Computational budget**: Training time constraints?
4. **Model complexity**: How many other features?

**Guidelines:**
- Small dataset (< 100K records): Use dim=8-16
- Medium dataset (100K-1M records): Use dim=16-32
- Large dataset (> 1M records): Use dim=32-64
- Always validate with cross-validation!

---

## Comparison Summary

| Aspect | Hashed Features | Embeddings |
|--------|----------------|------------|
| **Dimensionality** | Fixed (e.g., 100) | Fixed (e.g., 16) |
| **Parameters** | 0 (no learning) | vocab_size × dim |
| **Cold Start** | Excellent (automatic) | Poor (needs unknown token) |
| **Vocabulary** | Not needed | Required |
| **Captures Relationships** | No | Yes (learned) |
| **Memory Efficiency** | Good | Excellent |
| **Collision/Loss** | Yes (bucketing) | No (with sufficient dim) |
| **Training Required** | No | Yes |
| **Best For** | Simple models, changing vocab | Neural networks, rich data |

---

## Recommendations

### Use Hashed Features When:
- Using traditional ML (random forests, gradient boosting)
- Vocabulary constantly changes
- Cold start is critical requirement
- Limited training data
- Interpretability less important

### Use Embeddings When:
- Using neural networks
- Have sufficient training data (>50K samples)
- Want to capture airport relationships
- Vocabulary is relatively stable
- Model performance is critical

### Hybrid Approach:
Combine both! Use hashed features as backup for rare/unknown airports while using embeddings for frequent airports.
