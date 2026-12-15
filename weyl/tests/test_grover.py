import numpy as np
import pytest

from weyl.quantum.computing.grover import (
    grover_oracle,
    grover_diffusion,
    grover_iteration,
    grover_search,
)


def test_grover_oracle_marks_correct_state():
    oracle = grover_oracle(2, [2])

    expected = np.diag([1, 1, -1, 1])

    assert np.allclose(oracle, expected)


def test_grover_oracle_is_unitary():
    oracle = grover_oracle(3, [1, 5])

    assert np.allclose(
        oracle.conj().T @ oracle,
        np.eye(8),
    )


def test_grover_diffusion_is_unitary():
    diffusion = grover_diffusion(2)

    assert np.allclose(
        diffusion.conj().T @ diffusion,
        np.eye(4),
    )


def test_grover_diffusion_is_hermitian():
    diffusion = grover_diffusion(2)

    assert np.allclose(
        diffusion,
        diffusion.conj().T,
    )


def test_grover_diffusion_preserves_uniform_state():
    state = np.ones(4, dtype=complex) / 2

    diffusion = grover_diffusion(2)

    result = diffusion @ state

    assert np.allclose(result, state)


def test_grover_iteration_amplifies_marked_state():
    state = np.ones(4, dtype=complex) / 2

    oracle = grover_oracle(2, [2])
    diffusion = grover_diffusion(2)

    result = grover_iteration(state, oracle, diffusion)

    assert np.isclose(abs(result[2]) ** 2, 1.0)


def test_grover_search_finds_marked_state():
    result = grover_search(4, [7])

    assert np.argmax(result["probabilities"]) == 7
    assert result["success_probability"] > 0.95


def test_grover_search_returns_normalized_state():
    result = grover_search(3, [5])

    assert np.isclose(
        np.linalg.norm(result["state"]),
        1.0,
    )


def test_grover_search_probability_sum_is_one():
    result = grover_search(3, [5])

    assert np.isclose(
        np.sum(result["probabilities"]),
        1.0,
    )


def test_grover_search_supports_multiple_marked_states():
    result = grover_search(3, [1, 5])

    assert result["success_probability"] > 0.9
def test_grover_probability_matches_theory():
    number_of_qubits = 4
    number_of_states = 2 ** number_of_qubits
    iterations = 3

    theta = np.arcsin(1 / np.sqrt(number_of_states))

    theoretical_probability = np.sin(
        (2 * iterations + 1) * theta
    ) ** 2

    result = grover_search(
        number_of_qubits,
        [7],
        iterations=iterations,
    )

    assert np.isclose(
        result["success_probability"],
        theoretical_probability,
    )


def test_grover_preserves_probability_after_multiple_iterations():
    result = grover_search(
        4,
        [7],
        iterations=5,
    )

    assert np.isclose(
        np.sum(result["probabilities"]),
        1.0,
    )