
import numpy as np
import pytest

from weyl.quantum.density_matrices import (
    density_matrix_from_state,
    density_matrix_from_ensemble,
    validate_density_matrix,
    density_matrix_eigenvalues,
    calculate_purity,
    is_pure_density_matrix,
    is_mixed_density_matrix,
)


def test_pure_zero_state():
    state = np.array([1, 0], dtype=complex)

    rho = density_matrix_from_state(state)

    expected = np.array([
        [1, 0],
        [0, 0]
    ], dtype=complex)

    assert np.allclose(rho, expected)


def test_pure_one_state():
    state = np.array([0, 1], dtype=complex)

    rho = density_matrix_from_state(state)

    expected = np.array([
        [0, 0],
        [0, 1]
    ], dtype=complex)

    assert np.allclose(rho, expected)


def test_plus_state_density_matrix():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    rho = density_matrix_from_state(state)

    expected = np.array([
        [0.5, 0.5],
        [0.5, 0.5]
    ], dtype=complex)

    assert np.allclose(rho, expected)


def test_complex_state_density_matrix():
    state = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    rho = density_matrix_from_state(state)

    expected = np.array([
        [0.5, -0.5j],
        [0.5j, 0.5]
    ], dtype=complex)

    assert np.allclose(rho, expected)


def test_density_matrix_is_hermitian():
    state = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    rho = density_matrix_from_state(state)

    assert np.allclose(rho, rho.conj().T)


def test_density_matrix_has_unit_trace():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    rho = density_matrix_from_state(state)

    assert np.isclose(np.trace(rho), 1.0)


def test_pure_state_has_unit_purity():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    rho = density_matrix_from_state(state)

    assert np.isclose(calculate_purity(rho), 1.0)


def test_equal_mixture_of_zero_and_one():
    states = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
    ]

    rho = density_matrix_from_ensemble(
        states,
        [0.5, 0.5]
    )

    expected = np.array([
        [0.5, 0],
        [0, 0.5]
    ], dtype=complex)

    assert np.allclose(rho, expected)


def test_equal_mixture_has_half_purity():
    states = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
    ]

    rho = density_matrix_from_ensemble(states, [0.5, 0.5])

    assert np.isclose(calculate_purity(rho), 0.5)


def test_mixed_state_classification():
    states = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
    ]

    rho = density_matrix_from_ensemble(states, [0.5, 0.5])

    assert is_mixed_density_matrix(rho)
    assert not is_pure_density_matrix(rho)


def test_pure_state_classification():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    rho = density_matrix_from_state(state)

    assert is_pure_density_matrix(rho)
    assert not is_mixed_density_matrix(rho)


def test_eigenvalues_of_pure_state():
    state = np.array([1, 0], dtype=complex)

    rho = density_matrix_from_state(state)

    eigenvalues = density_matrix_eigenvalues(rho)

    assert np.allclose(eigenvalues, [0, 1])


def test_eigenvalues_of_maximally_mixed_state():
    rho = np.eye(2, dtype=complex) / 2

    eigenvalues = density_matrix_eigenvalues(rho)

    assert np.allclose(eigenvalues, [0.5, 0.5])


def test_valid_density_matrix():
    rho = np.eye(2, dtype=complex) / 2

    assert validate_density_matrix(rho)


def test_non_hermitian_matrix_is_invalid():
    rho = np.array([
        [0.5, 0.2],
        [0.1, 0.5]
    ], dtype=complex)

    assert not validate_density_matrix(rho)


def test_non_unit_trace_matrix_is_invalid():
    rho = np.eye(2, dtype=complex)

    assert not validate_density_matrix(rho)


def test_negative_eigenvalue_matrix_is_invalid():
    rho = np.array([
        [1.2, 0],
        [0, -0.2]
    ], dtype=complex)

    assert not validate_density_matrix(rho)


def test_non_square_matrix_is_invalid():
    rho = np.array([
        [0.5, 0, 0],
        [0, 0.5, 0]
    ], dtype=complex)

    assert not validate_density_matrix(rho)


def test_empty_matrix_is_invalid():
    assert not validate_density_matrix(np.array([]))


def test_non_finite_matrix_is_invalid():
    rho = np.array([
        [np.nan, 0],
        [0, 1]
    ], dtype=complex)

    assert not validate_density_matrix(rho)


def test_reject_unnormalized_pure_state():
    with pytest.raises(ValueError):
        density_matrix_from_state(np.array([1, 1]))


def test_reject_zero_state():
    with pytest.raises(ValueError):
        density_matrix_from_state(np.array([0, 0]))


def test_reject_empty_state():
    with pytest.raises(ValueError):
        density_matrix_from_state(np.array([]))


def test_reject_invalid_ensemble_probabilities():
    states = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
    ]

    with pytest.raises(ValueError):
        density_matrix_from_ensemble(states, [0.3, 0.3])


def test_reject_negative_probability():
    states = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
    ]

    with pytest.raises(ValueError):
        density_matrix_from_ensemble(states, [1.2, -0.2])


def test_reject_mismatched_state_dimensions():
    states = [
        np.array([1, 0], dtype=complex),
        np.array([1, 0, 0], dtype=complex),
    ]

    with pytest.raises(ValueError):
        density_matrix_from_ensemble(states, [0.5, 0.5])


def test_reject_unnormalized_ensemble_state():
    states = [
        np.array([1, 0], dtype=complex),
        np.array([1, 1], dtype=complex),
    ]

    with pytest.raises(ValueError):
        density_matrix_from_ensemble(states, [0.5, 0.5])


def test_invalid_matrix_has_no_purity_classification():
    rho = np.eye(2, dtype=complex)

    assert not is_pure_density_matrix(rho)
    assert not is_mixed_density_matrix(rho)


def test_mixed_state_from_three_states():
    states = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
        np.array([1, 1], dtype=complex) / np.sqrt(2),
    ]

    rho = density_matrix_from_ensemble(
        states,
        [0.25, 0.25, 0.5]
    )

    assert validate_density_matrix(rho)
    assert np.isclose(np.trace(rho), 1.0)
    assert calculate_purity(rho) < 1.0


def test_invalid_density_matrix_eigenvalue_request():
    rho = np.eye(2, dtype=complex)

    with pytest.raises(ValueError):
        density_matrix_eigenvalues(rho)


def test_invalid_density_matrix_purity_request():
    rho = np.eye(2, dtype=complex)

    with pytest.raises(ValueError):
        calculate_purity(rho)
