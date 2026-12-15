import numpy as np
import pytest

from weyl.quantum.computing.amplitude_amplification import (
    build_phase_oracle,
    apply_phase_oracle,
    build_reflection_operator,
    apply_reflection,
    amplitude_amplification,
    sample_amplified_state,
    run_amplitude_amplification,
)


def uniform_state(number_of_qubits):
    dimension = 2**number_of_qubits
    return np.ones(dimension, dtype=complex) / np.sqrt(dimension)


def test_phase_oracle_flips_marked_diagonal_entries():
    oracle = build_phase_oracle(2, [1, 3])
    assert np.allclose(np.diag(oracle), [1, -1, 1, -1])


def test_phase_oracle_is_unitary():
    oracle = build_phase_oracle(3, [2, 5])
    assert np.allclose(oracle.conj().T @ oracle, np.eye(8))


def test_phase_oracle_rejects_invalid_qubit_count():
    with pytest.raises(ValueError):
        build_phase_oracle(0, [0])


@pytest.mark.parametrize(
    "indices",
    [
        [],
        [0, 0],
        [-1],
        [4],
        [1.5],
        [True],
    ],
)
def test_phase_oracle_rejects_invalid_indices(indices):
    with pytest.raises(ValueError):
        build_phase_oracle(2, indices)


def test_apply_phase_oracle():
    state = uniform_state(2)
    result = apply_phase_oracle(state, [1])
    expected = state.copy()
    expected[1] *= -1
    assert np.allclose(result, expected)


def test_apply_phase_oracle_preserves_norm():
    state = uniform_state(3)
    result = apply_phase_oracle(state, [0, 2, 5])
    assert np.isclose(np.linalg.norm(result), 1.0)


def test_reflection_operator_is_hermitian():
    state = uniform_state(2)
    reflection = build_reflection_operator(state)
    assert np.allclose(reflection, reflection.conj().T)


def test_reflection_operator_is_unitary():
    state = uniform_state(2)
    reflection = build_reflection_operator(state)
    assert np.allclose(reflection.conj().T @ reflection, np.eye(4))


def test_reflection_leaves_reference_state_unchanged():
    state = uniform_state(2)
    result = apply_reflection(state, state)
    assert np.allclose(result, state)


def test_reflection_rejects_mismatched_dimensions():
    with pytest.raises(ValueError):
        apply_reflection(uniform_state(1), uniform_state(2))


def test_amplification_increases_marked_probability():
    state = uniform_state(2)
    initial_probability = abs(state[2]) ** 2

    result = amplitude_amplification(state, [2], iterations=1)

    assert result["marked_probability"] > initial_probability
    assert np.isclose(result["marked_probability"], 1.0)


def test_amplification_handles_multiple_marked_states():
    state = uniform_state(3)
    result = amplitude_amplification(state, [0, 1], iterations=1)

    assert result["marked_probability"] > result["initial_marked_probability"]


def test_amplification_preserves_normalization():
    state = uniform_state(3)
    result = amplitude_amplification(state, [2, 5], iterations=3)

    assert np.isclose(result["norm"], 1.0)
    assert np.isclose(np.sum(result["probabilities"]), 1.0)


def test_amplification_returns_history():
    state = uniform_state(2)
    result = amplitude_amplification(state, [2], iterations=3)

    assert len(result["history"]) == 4


def test_amplification_automatically_selects_iterations():
    state = uniform_state(3)
    result = amplitude_amplification(state, [3])

    assert result["iterations"] >= 0
    assert result["marked_probability"] > result["initial_marked_probability"]


def test_amplification_with_all_states_marked():
    state = uniform_state(2)
    result = amplitude_amplification(state, [0, 1, 2, 3])

    assert result["iterations"] == 0
    assert np.isclose(result["marked_probability"], 1.0)


def test_amplification_with_zero_marked_amplitude():
    state = np.array([1, 0, 0, 0], dtype=complex)
    result = amplitude_amplification(state, [1])

    assert result["iterations"] == 0
    assert np.isclose(result["marked_probability"], 0.0)


@pytest.mark.parametrize("iterations", [-1, 1.5, True])
def test_amplification_rejects_invalid_iterations(iterations):
    with pytest.raises(ValueError):
        amplitude_amplification(uniform_state(2), [1], iterations)


def test_amplification_rejects_unnormalized_state():
    with pytest.raises(ValueError):
        amplitude_amplification(np.array([1, 1, 1, 1]), [1])


def test_amplification_rejects_non_power_of_two_state():
    with pytest.raises(ValueError):
        amplitude_amplification(np.ones(3) / np.sqrt(3), [1])


def test_sampling_returns_requested_shots():
    counts = sample_amplified_state([0.5, 0.5], shots=500, seed=7)
    assert sum(counts.values()) == 500


def test_sampling_is_reproducible():
    probabilities = [0.1, 0.2, 0.3, 0.4]
    first = sample_amplified_state(probabilities, shots=100, seed=42)
    second = sample_amplified_state(probabilities, shots=100, seed=42)
    assert first == second


def test_sampling_uses_binary_bitstrings():
    counts = sample_amplified_state([0, 0, 1, 0], shots=20, seed=1)
    assert counts == {"10": 20}


@pytest.mark.parametrize(
    "probabilities",
    [
        [0.5, 0.4],
        [-0.1, 1.1],
        [float("nan"), 0.0],
        [0.2, 0.2, 0.2],
    ],
)
def test_sampling_rejects_invalid_probabilities(probabilities):
    with pytest.raises(ValueError):
        sample_amplified_state(probabilities)


@pytest.mark.parametrize("shots", [0, -1, 1.5, True])
def test_sampling_rejects_invalid_shots(shots):
    with pytest.raises(ValueError):
        sample_amplified_state([0.5, 0.5], shots=shots)


def test_run_amplification_returns_counts():
    result = run_amplitude_amplification(
        uniform_state(2),
        [2],
        iterations=1,
        shots=100,
        seed=10,
    )

    assert sum(result["counts"].values()) == 100
    assert result["marked_probability"] > 0.9