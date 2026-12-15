
import numpy as np
import pytest

from weyl.quantum.observables import (
    validate_observable,
    observable_eigensystem,
    measurement_probabilities,
    post_measurement_state,
    measure_observable,
)

from weyl.quantum.density_matrices import (
    density_matrix_from_state,
)


I = np.eye(2, dtype=complex)

X = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

Y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=complex)

Z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)


def test_valid_observable():
    assert validate_observable(X)


def test_non_hermitian_observable():
    invalid = np.array([[0, 1], [0, 0]], dtype=complex)
    assert not validate_observable(invalid)


def test_nonsquare_observable():
    assert not validate_observable(np.ones((2, 3)))


def test_empty_observable():
    assert not validate_observable(np.empty((0, 0)))


def test_nonfinite_observable():
    invalid = np.array([[1, np.inf], [0, 1]])
    assert not validate_observable(invalid)


def test_invalid_tolerance():
    with pytest.raises(ValueError):
        validate_observable(X, tolerance=-1)


def test_pauli_z_eigenvalues():
    values, _ = observable_eigensystem(Z)
    assert np.allclose(values, [-1, 1])


def test_pauli_x_eigenvalues():
    values, _ = observable_eigensystem(X)
    assert np.allclose(values, [-1, 1])


def test_identity_degenerate_eigenspace():
    values, projectors = observable_eigensystem(I)

    assert np.allclose(values, [1])
    assert len(projectors) == 1
    assert np.allclose(projectors[0], I)


def test_projectors_are_hermitian():
    _, projectors = observable_eigensystem(X)

    for projector in projectors:
        assert np.allclose(projector, projector.conj().T)


def test_projectors_are_idempotent():
    _, projectors = observable_eigensystem(X)

    for projector in projectors:
        assert np.allclose(projector @ projector, projector)


def test_projectors_sum_to_identity():
    _, projectors = observable_eigensystem(X)

    assert np.allclose(sum(projectors), I)


def test_z_measurement_zero_state():
    state = np.array([1, 0], dtype=complex)

    probabilities = measurement_probabilities(state, Z)

    assert np.allclose(probabilities, [0, 1])


def test_z_measurement_one_state():
    state = np.array([0, 1], dtype=complex)

    probabilities = measurement_probabilities(state, Z)

    assert np.allclose(probabilities, [1, 0])


def test_x_measurement_plus_state():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    probabilities = measurement_probabilities(state, X)

    assert np.allclose(probabilities, [0, 1])


def test_x_measurement_zero_state():
    state = np.array([1, 0], dtype=complex)

    probabilities = measurement_probabilities(state, X)

    assert np.allclose(probabilities, [0.5, 0.5])


def test_density_matrix_measurement():
    state = np.array([1, 0], dtype=complex)
    rho = density_matrix_from_state(state)

    probabilities = measurement_probabilities(rho, Z)

    assert np.allclose(probabilities, [0, 1])


def test_maximally_mixed_state_measurement():
    rho = I / 2

    probabilities = measurement_probabilities(rho, Z)

    assert np.allclose(probabilities, [0.5, 0.5])


def test_probability_normalization():
    state = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    probabilities = measurement_probabilities(state, Z)

    assert np.isclose(np.sum(probabilities), 1.0)


def test_unnormalized_state_is_normalized_internally():
    state = np.array([3, 0], dtype=complex)

    probabilities = measurement_probabilities(state, Z)

    assert np.allclose(probabilities, [0, 1])


def test_invalid_state_dimension():
    state = np.array([1, 0, 0], dtype=complex)

    with pytest.raises(ValueError):
        measurement_probabilities(state, Z)


def test_zero_state_rejected():
    state = np.array([0, 0], dtype=complex)

    with pytest.raises(ValueError):
        measurement_probabilities(state, Z)


def test_post_measurement_pure_state():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    result = post_measurement_state(state, Z, 1)

    assert np.allclose(result, [1, 0])


def test_post_measurement_density_matrix():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = density_matrix_from_state(state)

    result = post_measurement_state(rho, Z, 1)

    expected = np.array([
        [1, 0],
        [0, 0]
    ], dtype=complex)

    assert np.allclose(result, expected)


def test_degenerate_measurement_preserves_subspace_coherence():
    observable = np.diag([1, 1, 2]).astype(complex)

    state = np.array([1, 1, 1], dtype=complex) / np.sqrt(3)

    result = post_measurement_state(state, observable, 1)

    expected = np.array([1, 1, 0], dtype=complex) / np.sqrt(2)

    assert np.allclose(result, expected)


def test_invalid_measurement_outcome():
    state = np.array([1, 0], dtype=complex)

    with pytest.raises(ValueError):
        post_measurement_state(state, Z, 5)


def test_zero_probability_post_measurement():
    state = np.array([1, 0], dtype=complex)

    with pytest.raises(ValueError):
        post_measurement_state(state, Z, -1)


def test_measure_observable_shots():
    state = np.array([1, 0], dtype=complex)

    outcomes = measure_observable(
        state,
        Z,
        shots=100,
        rng=np.random.default_rng(42)
    )

    assert len(outcomes) == 100
    assert np.all(outcomes == 1)


def test_measure_observable_reproducible():
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)

    result1 = measure_observable(
        state, Z, shots=100,
        rng=np.random.default_rng(42)
    )

    result2 = measure_observable(
        state, Z, shots=100,
        rng=np.random.default_rng(42)
    )

    assert np.array_equal(result1, result2)


def test_invalid_shots():
    state = np.array([1, 0], dtype=complex)

    with pytest.raises(ValueError):
        measure_observable(state, Z, shots=0)


def test_invalid_rng():
    state = np.array([1, 0], dtype=complex)

    with pytest.raises(ValueError):
        measure_observable(state, Z, rng="invalid")


def test_probabilities_are_nonnegative():
    state = np.array([1, 1j], dtype=complex) / np.sqrt(2)

    probabilities = measurement_probabilities(state, Y)

    assert np.all(probabilities >= 0)