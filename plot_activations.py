import matplotlib.pyplot as plt
import numpy as np

from activations import (
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
)


def plot_all():
    z = np.linspace(-6, 6, 400)

    sigmoid_vals = sigmoid(z)
    sigmoid_grad = sigmoid_derivative(z)

    relu_vals = relu(z)
    relu_grad = relu_derivative(z)

    tanh_vals = tanh(z)
    tanh_grad = tanh_derivative(z)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].plot(z, sigmoid_vals, label="Sigmoid", color="blue")
    axes[0].plot(z, sigmoid_grad, label="Sigmoid derivative", color="red", linestyle="--")
    axes[0].set_title("Sigmoid")
    axes[0].set_xlabel("z")
    axes[0].set_ylabel("Activation / Gradient")
    axes[0].legend()

    axes[1].plot(z, relu_vals, label="ReLU", color="blue")
    axes[1].plot(z, relu_grad, label="ReLU derivative", color="red", linestyle="--")
    axes[1].set_title("ReLU")
    axes[1].set_xlabel("z")
    axes[1].set_ylabel("Activation / Gradient")
    axes[1].legend()

    axes[2].plot(z, tanh_vals, label="tanh", color="blue")
    axes[2].plot(z, tanh_grad, label="tanh derivative", color="red", linestyle="--")
    axes[2].set_title("tanh")
    axes[2].set_xlabel("z")
    axes[2].set_ylabel("Activation / Gradient")
    axes[2].legend()

    fig.suptitle("Activation Functions and Gradients", fontsize=14)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_all()
