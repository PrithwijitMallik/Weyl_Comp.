
import numpy as np
import pytest

from weyl.quantum.computing.qft import (
    quantum_fourier_transform,
    build_qft_circuit,
)
from weyl.quantum.computing.simulator import simulate_circuit


def test_qft_matrix_shape():
    F = quantum_fourier_transform(3)
    assert F.shape == (8, 8)


def test_qft_is_unitary():
    F = quantum_fourier_transform(2)
    assert np.allclose(F.conj().T @ F, np.eye(4))


def test_qft_inverse():
    F = quantum_fourier_transform(3)
    assert np.allclose(F.conj().T @ F, np.eye(8))


def test_qft_zero_state_produces_uniform_superposition():
    F = quantum_fourier_transform(3)

    state = np.zeros(8, dtype=complex)
    state[0] = 1

    result = F @ state
    expected = np.ones(8, dtype=complex) / np.sqrt(8)

    assert np.allclose(result, expected)


def test_qft_correct_phase_pattern():
    F = quantum_fourier_transform(2)

    state = np.zeros(4, dtype=complex)
    state[1] = 1

    result = F @ state
    expected = np.array([1, 1j, -1, -1j]) / 2

    assert np.allclose(result, expected)


def test_qft_preserves_state_normalization():
    F = quantum_fourier_transform(3)

    state = np.array([1, 1j, 0, 0, 0, 0, 0, 0], dtype=complex)
    state = state / np.linalg.norm(state)

    result = F @ state

    assert np.isclose(np.linalg.norm(result), 1.0)


@pytest.mark.parametrize("number_of_qubits", [0, -1, 1.5, True])
def test_qft_rejects_invalid_qubit_count(number_of_qubits):
    with pytest.raises(ValueError):
        quantum_fourier_transform(number_of_qubits)


# Circuit-level QFT tests

@pytest.mark.parametrize("number_of_qubits", [1, 2, 3, 4])
def test_qft_circuit_matches_qft_matrix(number_of_qubits):
    dimension = 2 ** number_of_qubits

    circuit = build_qft_circuit(number_of_qubits)

    circuit_matrix = np.column_stack([
        simulate_circuit(
            circuit,
            np.eye(dimension, dtype=complex)[:, i]
        )
        for i in range(dimension)
    ])

    exact_matrix = quantum_fourier_transform(number_of_qubits)

    assert np.allclose(circuit_matrix, exact_matrix, atol=1e-10)


@pytest.mark.parametrize("number_of_qubits", [0, -1, 1.5, True])
def test_qft_circuit_rejects_invalid_qubit_count(number_of_qubits):
    with pytest.raises(ValueError):
        build_qft_circuit(number_of_qubits)

from weyl.quantum.computing.qft import build_approximate_qft_circuit


def test_approximate_qft_maximum_degree_matches_exact_qft():
    number_of_qubits = 4

    approximate = build_approximate_qft_circuit(
        number_of_qubits,
        approximation_degree=number_of_qubits - 1
    )

    exact = build_qft_circuit(number_of_qubits)

    assert len(approximate.operations) == len(exact.operations)

    dimension = 2 ** number_of_qubits

    approximate_matrix = np.column_stack([
        simulate_circuit(
            approximate,
            np.eye(dimension, dtype=complex)[:, i]
        )
        for i in range(dimension)
    ])

    exact_matrix = quantum_fourier_transform(number_of_qubits)

    assert np.allclose(approximate_matrix, exact_matrix, atol=1e-10)


def test_approximate_qft_uses_fewer_gates():
    number_of_qubits = 5

    approximate = build_approximate_qft_circuit(
        number_of_qubits,
        approximation_degree=1
    )

    exact = build_qft_circuit(number_of_qubits)

    assert len(approximate.operations) < len(exact.operations)


@pytest.mark.parametrize(
    "number_of_qubits, approximation_degree",
    [(0, 1), (-1, 1), (1.5, 1), (True, 1), (3, 0), (3, -1), (3, 1.5), (3, True)]
)
def test_approximate_qft_rejects_invalid_parameters(
    number_of_qubits,
    approximation_degree
):
    with pytest.raises(ValueError):
        build_approximate_qft_circuit(
            number_of_qubits,
            approximation_degree
        )
