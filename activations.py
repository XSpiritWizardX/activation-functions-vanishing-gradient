import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid activation."""
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
    """Gradient of the sigmoid activation."""
    s = sigmoid(z)
    return s * (1 - s)


def relu(z: np.ndarray) -> np.ndarray:
    """ReLU activation."""
    return np.maximum(0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Gradient of ReLU."""
    return np.where(z > 0, 1, 0)


def tanh(z: np.ndarray) -> np.ndarray:
    """tanh activation."""
    return np.tanh(z)


def tanh_derivative(z: np.ndarray) -> np.ndarray:
    """Gradient of tanh."""
    return 1 - np.tanh(z) ** 2
