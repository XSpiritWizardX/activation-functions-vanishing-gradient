import numpy as np
import numpy.testing as npt

from activations import (
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
)


def test_relu_outputs_and_gradients():
    z = np.array([-2.0, -1.0, 0.0, 1.5, 3.0])
    npt.assert_allclose(relu(z), [0.0, 0.0, 0.0, 1.5, 3.0])
    npt.assert_allclose(relu_derivative(z), [0, 0, 0, 1, 1])


def test_sigmoid_value_and_derivative_at_zero():
    z = np.array([0.0])
    npt.assert_allclose(sigmoid(z), [0.5])
    npt.assert_allclose(sigmoid_derivative(z), [0.25])


def test_tanh_value_and_derivative_at_zero():
    z = np.array([0.0])
    npt.assert_allclose(tanh(z), [0.0])
    npt.assert_allclose(tanh_derivative(z), [1.0])


def test_shapes_are_preserved():
    z = np.linspace(-5, 5, 17).reshape(17, 1)
    for fn in (sigmoid, sigmoid_derivative, relu, relu_derivative, tanh, tanh_derivative):
        assert fn(z).shape == z.shape


def test_saturated_regions_have_small_gradients():
    z = np.array([-10.0, 10.0])
    npt.assert_allclose(sigmoid_derivative(z), [0.0, 0.0], atol=1e-4)
    npt.assert_allclose(tanh_derivative(z), [0.0, 0.0], atol=1e-4)
