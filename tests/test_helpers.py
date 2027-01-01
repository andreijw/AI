"""Tests for the shared helpers in tests/helpers.py: the numerical gradient checks and the
source parse cache."""

import ast

import numpy as np
import pytest

from tests.helpers import assert_gradients_match, numerical_grad, parse_source, source_nodes


def test_numerical_grad_matches_known_derivative():
    # loss = sum(w ** 2)  =>  d loss / d w = 2 * w
    w = np.array([[1.0, -2.0], [0.5, 3.0]])

    grad = numerical_grad(lambda: float(np.sum(w**2)), w)

    np.testing.assert_allclose(grad, 2 * w, rtol=1e-6, atol=1e-8)


def test_numerical_grad_restores_the_parameter():
    w = np.array([0.3, -1.7, 2.0])
    before = w.copy()

    numerical_grad(lambda: float(np.sum(np.sin(w))), w)

    np.testing.assert_array_equal(w, before)


def test_numerical_grad_rejects_non_float64_parameter():
    w = np.array([1.0, 2.0], dtype=np.float32)

    with pytest.raises(ValueError, match="float64"):
        numerical_grad(lambda: float(np.sum(w**2)), w)


def test_assert_gradients_match_accepts_correct_gradients():
    w = np.array([1.0, -2.0, 0.5])
    b = np.array([0.25])

    def loss() -> float:
        return float(np.sum(w**3) + 4.0 * b[0])

    assert_gradients_match(loss, {"w": w, "b": b}, {"w": 3 * w**2, "b": np.array([4.0])})


def test_assert_gradients_match_names_the_parameter_with_a_wrong_sign():
    w = np.array([1.0, -2.0, 0.5])
    b = np.array([0.25])

    def loss() -> float:
        return float(np.sum(w**3) + 4.0 * b[0])

    with pytest.raises(AssertionError, match="'w'"):
        assert_gradients_match(loss, {"w": w, "b": b}, {"w": -3 * w**2, "b": np.array([4.0])})


def test_assert_gradients_match_reports_a_parameter_without_a_gradient():
    w = np.array([1.0])

    with pytest.raises(AssertionError, match="no analytic gradient"):
        assert_gradients_match(lambda: float(w[0] ** 2), {"w": w}, {})


def test_the_scans_parse_each_text_once_and_each_text_gets_its_own_tree():
    one, other = "import numpy\n", "import numpy as np\n"

    assert parse_source(one) is parse_source(one), "a text should be parsed once"
    assert parse_source(one) is not parse_source(other), "each text should be its own cache key"
    assert ast.dump(parse_source(other)) == ast.dump(ast.parse(other)), "the tree ast.parse gives"
    assert source_nodes(one) is source_nodes(one), "a text's tree should be walked once"
    assert source_nodes(other)[0] is parse_source(other), "the nodes of the cached tree"
    assert [ast.dump(node) for node in source_nodes(other)] == [
        ast.dump(node) for node in ast.walk(ast.parse(other))
    ], "the nodes ast.walk gives, in its order"
