"""
Complete Neural Network Example with Embeddings
================================================

This demonstrates how embeddings are used within a neural network
for flight delay prediction.
"""

import numpy as np
from typing import List, Tuple
import json


class SimpleNeuralNetwork:
    """
    Simplified neural network demonstrating embedding usage.

    In practice, use TensorFlow/PyTorch, but this shows the core concepts.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_size: int = 32):
        """
        Initialize neural network with embedding layer.

        Args:
            vocab_size: Number of unique airports
            embedding_dim: Size of embedding vectors
            hidden_size: Size of hidden layer
        """
        # Embedding layer: maps categorical input to dense vectors
        self.embedding_matrix = np.random.randn(vocab_size, embedding_dim) * 0.01

        # Dense layers for prediction
        # After embedding, we have embedding_dim features
        # Add other features (departure time, airline, etc.) in practice
        self.W1 = np.random.randn(embedding_dim, hidden_size) * 0.01
        self.b1 = np.zeros(hidden_size)

        self.W2 = np.random.randn(hidden_size, 1) * 0.01
        self.b2 = np.zeros(1)

    def forward(self, airport_idx: int) -> float:
        """
        Forward pass through the network.

        Args:
            airport_idx: Index of departure airport

        Returns:
            Predicted delay in minutes
        """
        # Step 1: Embedding lookup (this is the key step!)
        embedding = self.embedding_matrix[airport_idx]  # Shape: (embedding_dim,)

        # Step 2: Hidden layer with ReLU activation
        hidden = np.maximum(0, np.dot(embedding, self.W1) + self.b1)

        # Step 3: Output layer
        output = np.dot(hidden, self.W2) + self.b2

        return float(output[0])

    def get_embedding(self, airport_idx: int) -> np.ndarray:
        """Get the embedding vector for an airport."""
        return self.embedding_matrix[airport_idx]

    def count_parameters(self) -> dict:
        """Count total parameters in the network."""
        embedding_params = self.embedding_matrix.size
        w1_params = self.W1.size
        b1_params = self.b1.size
        w2_params = self.W2.size
        b2_params = self.b2.size

        total = embedding_params + w1_params + b1_params + w2_params + b2_params

        return {
            'embedding_layer': embedding_params,
            'hidden_layer': w1_params + b1_params,
            'output_layer': w2_params + b2_params,
            'total': total
        }


def demonstrate_nn_with_embeddings():
    """
    Demonstrate how embeddings work in a neural network.
    """
    print("=" * 80)
    print("NEURAL NETWORK WITH EMBEDDINGS - COMPLETE EXAMPLE")
    print("=" * 80)

    # Setup
    vocab_size = 348  # 347 airports + 1 unknown
    embedding_dim = 16
    hidden_size = 32

    # Build vocabulary
    airports = ["<UNKNOWN>", "JFK", "LAX", "ORD", "DFW", "ATL", "SFO", "SEA"]
    airport_to_idx = {airport: idx for idx, airport in enumerate(airports)}

    # Create model
    model = SimpleNeuralNetwork(vocab_size, embedding_dim, hidden_size)

    print(f"\nModel Architecture:")
    print("-" * 80)
    print(f"Input: Airport code (categorical)")
    print(f"Embedding Layer: {vocab_size} airports → {embedding_dim}D vectors")
    print(f"Hidden Layer: {embedding_dim} → {hidden_size} (ReLU activation)")
    print(f"Output Layer: {hidden_size} → 1 (predicted delay in minutes)")

    params = model.count_parameters()
    print(f"\nParameter Counts:")
    print("-" * 80)
    print(f"Embedding layer: {params['embedding_layer']:,} parameters")
    print(f"Hidden layer: {params['hidden_layer']:,} parameters")
    print(f"Output layer: {params['output_layer']:,} parameters")
    print(f"Total: {params['total']:,} parameters")

    # Make predictions
    print(f"\n{'=' * 80}")
    print("PREDICTION EXAMPLES")
    print('=' * 80)

    test_airports = ["JFK", "LAX", "ORD", "DFW"]

    for airport in test_airports:
        idx = airport_to_idx.get(airport, 0)
        embedding = model.get_embedding(idx)
        prediction = model.forward(idx)

        print(f"\nAirport: {airport}")
        print(f"  Index: {idx}")
        print(f"  Embedding (first 8): {embedding[:8]}")
        print(f"  Predicted delay: {prediction:.2f} minutes")

    # Compare with one-hot encoding
    print(f"\n{'=' * 80}")
    print("COMPARISON: ONE-HOT ENCODING VS EMBEDDINGS")
    print('=' * 80)

    print(f"\nFor {vocab_size} airports:")
    print("-" * 80)

    print("\nOne-Hot Encoding Approach:")
    print(f"  Input size: {vocab_size} (sparse, 99.7% zeros)")
    print(f"  First layer: {vocab_size} × {hidden_size} = {vocab_size * hidden_size:,} parameters")
    print(f"  Memory per sample: {vocab_size * 4:,} bytes")

    print("\nEmbedding Approach:")
    print(f"  Input size: {embedding_dim} (dense, 0% zeros)")
    print(f"  Embedding: {vocab_size} × {embedding_dim} = {vocab_size * embedding_dim:,} parameters")
    print(f"  First layer: {embedding_dim} × {hidden_size} = {embedding_dim * hidden_size:,} parameters")
    print(f"  Memory per sample: {embedding_dim * 4:,} bytes")

    print("\nAdvantages of Embeddings:")
    one_hot_first_layer = vocab_size * hidden_size
    embedding_total = vocab_size * embedding_dim + embedding_dim * hidden_size
    savings = (1 - embedding_total / one_hot_first_layer) * 100

    print(f"  ✓ Parameter reduction: {savings:.1f}% fewer parameters")
    print(f"  ✓ Dense representation: No wasted computation on zeros")
    print(f"  ✓ Learned similarities: Similar airports have similar vectors")
    print(f"  ✓ Better generalization: Transfers knowledge between airports")


def tensorflow_example():
    """
    Show how this would be implemented in TensorFlow/Keras.
    """
    print("\n" + "=" * 80)
    print("TENSORFLOW/KERAS IMPLEMENTATION")
    print("=" * 80)

    example_code = '''
import tensorflow as tf
from tensorflow import keras

# Define model architecture
model = keras.Sequential([
    # Embedding layer: converts airport index to dense vector
    keras.layers.Embedding(
        input_dim=348,        # vocab_size (347 airports + 1 unknown)
        output_dim=16,        # embedding_dim
        input_length=1,       # single airport input
        name='airport_embedding'
    ),

    # Flatten the embedding (from 2D to 1D)
    keras.layers.Flatten(),

    # Hidden layer
    keras.layers.Dense(32, activation='relu', name='hidden'),

    # Output layer
    keras.layers.Dense(1, name='output')  # Predicted delay
])

# Compile model
model.compile(
    optimizer='adam',
    loss='mse',  # Mean squared error for regression
    metrics=['mae']  # Mean absolute error
)

# Training
# X_train: array of airport indices [0, 1, 2, ..., 347]
# y_train: array of actual delays in minutes
model.fit(X_train, y_train, epochs=50, batch_size=32)

# Prediction
airport_idx = 127  # JFK index
predicted_delay = model.predict([[airport_idx]])

# Extract learned embeddings
embedding_layer = model.get_layer('airport_embedding')
embedding_matrix = embedding_layer.get_weights()[0]
jfk_embedding = embedding_matrix[127]  # JFK's learned vector
'''

    print("\nComplete working example in TensorFlow:")
    print("-" * 80)
    print(example_code)

    pytorch_code = '''
import torch
import torch.nn as nn

class FlightDelayPredictor(nn.Module):
    def __init__(self, vocab_size=348, embedding_dim=16, hidden_size=32):
        super().__init__()

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # Neural network layers
        self.fc1 = nn.Linear(embedding_dim, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, airport_idx):
        # Convert airport index to embedding
        x = self.embedding(airport_idx)  # Shape: (batch_size, embedding_dim)

        # Hidden layer with ReLU
        x = self.relu(self.fc1(x))

        # Output layer
        x = self.fc2(x)

        return x

# Create model
model = FlightDelayPredictor()

# Training
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(50):
    optimizer.zero_grad()
    predictions = model(airport_indices)
    loss = criterion(predictions, actual_delays)
    loss.backward()
    optimizer.step()

# Prediction
airport_idx = torch.tensor([127])  # JFK
predicted_delay = model(airport_idx)

# Extract embeddings
jfk_embedding = model.embedding.weight[127]
'''

    print("\nEquivalent PyTorch implementation:")
    print("-" * 80)
    print(pytorch_code)


if __name__ == "__main__":
    demonstrate_nn_with_embeddings()
    tensorflow_example()
