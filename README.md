# Flight Delay Prediction: High-Cardinality Feature Handling

This project demonstrates two design patterns for handling high-cardinality categorical features in ML models, specifically for the "Departure Airport" feature in flight delay prediction.

## Problem Context

- **Task**: Predict flight arrival delays
- **Challenge**: Departure Airport feature has 347 unique values (high cardinality)
- **Issues**: 
  - High dimensionality with one-hot encoding
  - Incomplete vocabulary in training data
  - Cold start problem with new/unseen airports

## Design Patterns Implemented

### 1. Hashed Features (`hashed_features.py`)
Maps categorical values to fixed-size buckets using hash functions.

### 2. Embeddings (`embeddings.py`)
Learns dense, low-dimensional representations using neural network embedding layers.

## Files

- `hashed_features.py` - Implementation and demonstration of Hashed Feature pattern
- `embeddings.py` - Implementation and demonstration of Embeddings pattern
- `analysis_report.md` - Detailed analysis of both patterns, trade-offs, and recommendations
- `comparison_demo.py` - Side-by-side comparison of both approaches
- `requirements.txt` - Python dependencies

## Installation

```bash
# Install Python dependencies
pip install -r requirements.txt
```

## Usage

### Run Hashed Features Demo
```bash
python hashed_features.py
```

**Output includes:**
- Basic hashing examples
- Cold start handling demonstration
- Consistency verification
- Collision analysis for 347 airports
- One-hot encoded output examples

### Run Embeddings Demo
```bash
python embeddings.py
```

**Output includes:**
- Vocabulary building
- Encoding examples
- Neural network architecture
- One-hot vs. Embeddings comparison
- Embedding dimension trade-off analysis
- Multi-input model example

### Run Comparison Demo
```bash
python comparison_demo.py
```

**Output includes:**
- Side-by-side comparison
- Performance metrics
- Memory usage analysis
- Recommendations

## Key Findings

### Hashed Features
**Advantages:**
- ✅ Handles cold start perfectly
- ✅ No vocabulary management
- ✅ Simple implementation
- ✅ Works with any ML algorithm

**Trade-offs:**
- ❌ Hash collisions (5-15% accuracy loss)
- ❌ Cannot learn relationships between airports
- ❌ Fixed dimensionality

**Recommended Configuration:** 150-200 buckets for 347 airports

### Embeddings
**Advantages:**
- ✅ Learns semantic relationships
- ✅ Dense representation (no sparse matrices)
- ✅ Better accuracy
- ✅ Dimensionality reduction (347 → 16)

**Trade-offs:**
- ❌ Requires neural network
- ❌ Needs sufficient training data
- ❌ Embedding dimension choice is critical

**Recommended Configuration:** 16-32 dimensions for 347 airports

## Detailed Analysis

See `analysis_report.md` for comprehensive analysis including:
- How each pattern addresses high cardinality, incomplete vocabulary, and cold start
- Detailed trade-off analysis
- Mathematical comparisons
- Practical recommendations
- When to use each approach

## Requirements

- Python 3.8+
- NumPy
- TensorFlow 2.x
- Pandas
- Matplotlib (for visualizations)

## Author

Created for ML model design pattern demonstration.
