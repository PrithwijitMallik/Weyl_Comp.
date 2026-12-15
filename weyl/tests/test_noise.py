
import numpy as np
import pytest

from weyl.quantum.computing.noise import bit_flip_noise


def test_zero_probability_leaves_state_unchanged():
    rho = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex)

    result = bit_flip_noise(rho, 0.0)

    assert np.allclose(result, rho)


def test_probability_one_flips_state_completely():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = bit_flip_noise(rho, 1.0)

    expected = np.array([[0, 0], [0, 1]], dtype=complex)

    assert np.allclose(result, expected)


def test_intermediate_probability():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = bit_flip_noise(rho, 0.2)

    expected = np.diag([0.8, 0.2])

    assert np.allclose(result, expected)


def test_output_is_hermitian():
    rho = np.array([[0.7, 0.2j], [-0.2j, 0.3]], dtype=complex)

    result = bit_flip_noise(rho, 0.4)

    assert np.allclose(result, result.conj().T)


def test_trace_is_preserved():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = bit_flip_noise(rho, 0.4)

    assert np.isclose(np.trace(result), 1.0)


def test_output_is_positive_semidefinite():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = bit_flip_noise(rho, 0.4)

    eigenvalues = np.linalg.eigvalsh(result)

    assert np.all(eigenvalues >= -1e-10)


def test_plus_state_is_unchanged():
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())

    result = bit_flip_noise(rho, 0.3)

    assert np.allclose(result, rho)


def test_invalid_matrix_shape():
    rho = np.eye(3, dtype=complex)

    with pytest.raises(ValueError):
        bit_flip_noise(rho, 0.2)


def test_non_hermitian_matrix_is_rejected():
    rho = np.array([[0.5, 0.2], [0.1, 0.5]], dtype=complex)

    with pytest.raises(ValueError):
        bit_flip_noise(rho, 0.2)


def test_invalid_trace_is_rejected():
    rho = np.array([[0.5, 0], [0, 0.3]], dtype=complex)

    with pytest.raises(ValueError):
        bit_flip_noise(rho, 0.2)


def test_negative_eigenvalue_is_rejected():
    rho = np.array([[1.1, 0], [0, -0.1]], dtype=complex)

    with pytest.raises(ValueError):
        bit_flip_noise(rho, 0.2)


@pytest.mark.parametrize("probability", [-0.1, 1.1, True])
def test_invalid_probability_is_rejected(probability):
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    with pytest.raises(ValueError):
        bit_flip_noise(rho, probability)

from weyl.quantum.computing.noise import phase_flip_noise


def test_phase_flip_zero_probability():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)

    result = phase_flip_noise(rho, 0.0)

    assert np.allclose(result, rho)


def test_phase_flip_probability_one():
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())

    result = phase_flip_noise(rho, 1.0)

    expected = np.array([[0.5, -0.5], [-0.5, 0.5]])

    assert np.allclose(result, expected)


def test_phase_flip_intermediate_probability():
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())

    result = phase_flip_noise(rho, 0.2)

    expected = np.array([[0.5, 0.3], [0.3, 0.5]])

    assert np.allclose(result, expected)


def test_phase_flip_preserves_trace_and_hermiticity():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)

    result = phase_flip_noise(rho, 0.3)

    assert np.isclose(np.trace(result), 1.0)
    assert np.allclose(result, result.conj().T)


def test_phase_flip_preserves_positive_semidefiniteness():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)

    result = phase_flip_noise(rho, 0.3)

    assert np.all(np.linalg.eigvalsh(result) >= -1e-10)


def test_phase_flip_leaves_basis_state_unchanged():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = phase_flip_noise(rho, 0.4)

    assert np.allclose(result, rho)


@pytest.mark.parametrize("probability", [-0.1, 1.1, True])
def test_phase_flip_rejects_invalid_probability(probability):
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    with pytest.raises(ValueError):
        phase_flip_noise(rho, probability)

from weyl.quantum.computing.noise import depolarizing_noise


def test_depolarizing_zero_probability():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = depolarizing_noise(rho, 0.0)

    assert np.allclose(result, rho)


def test_depolarizing_intermediate_probability():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = depolarizing_noise(rho, 0.3)

    expected = np.diag([0.8, 0.2])

    assert np.allclose(result, expected)


def test_depolarizing_probability_one():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = depolarizing_noise(rho, 1.0)

    expected = np.diag([1/3, 2/3])

    assert np.allclose(result, expected)


def test_depolarizing_preserves_trace():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)

    result = depolarizing_noise(rho, 0.4)

    assert np.isclose(np.trace(result), 1.0)


def test_depolarizing_preserves_hermiticity():
    rho = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)

    result = depolarizing_noise(rho, 0.4)

    assert np.allclose(result, result.conj().T)


def test_depolarizing_preserves_positive_semidefiniteness():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = depolarizing_noise(rho, 0.4)

    assert np.all(np.linalg.eigvalsh(result) >= -1e-10)


@pytest.mark.parametrize("probability", [-0.1, 1.1, True])
def test_depolarizing_rejects_invalid_probability(probability):
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    with pytest.raises(ValueError):
        depolarizing_noise(rho, probability)

from weyl.quantum.computing.noise import apply_kraus_channel


def test_kraus_channel_bit_flip():
    p = 0.2
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)

    operators = [
        np.sqrt(1 - p) * identity,
        np.sqrt(p) * pauli_x,
    ]

    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = apply_kraus_channel(rho, operators)

    assert np.allclose(result, np.diag([0.8, 0.2]))


def test_kraus_channel_preserves_trace():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = apply_kraus_channel(rho, [np.eye(2, dtype=complex)])

    assert np.isclose(np.trace(result), 1.0)


def test_kraus_channel_preserves_hermiticity():
    rho = np.array([[0.5, 0.2j], [-0.2j, 0.5]], dtype=complex)

    result = apply_kraus_channel(rho, [np.eye(2, dtype=complex)])

    assert np.allclose(result, result.conj().T)


def test_kraus_channel_preserves_positive_semidefiniteness():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    result = apply_kraus_channel(rho, [np.eye(2, dtype=complex)])

    assert np.all(np.linalg.eigvalsh(result) >= -1e-10)


def test_kraus_channel_rejects_invalid_completeness():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    invalid_operator = 0.5 * np.eye(2, dtype=complex)

    with pytest.raises(ValueError):
        apply_kraus_channel(rho, [invalid_operator])


def test_kraus_channel_rejects_empty_operators():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    with pytest.raises(ValueError):
        apply_kraus_channel(rho, [])


def test_kraus_channel_rejects_wrong_operator_shape():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    with pytest.raises(ValueError):
        apply_kraus_channel(rho, [np.eye(3)])


def test_kraus_channel_rejects_non_finite_operator():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)

    invalid_operator = np.array(
        [[np.nan, 0], [0, 1]],
        dtype=complex
    )

    with pytest.raises(ValueError):
        apply_kraus_channel(rho, [invalid_operator])
