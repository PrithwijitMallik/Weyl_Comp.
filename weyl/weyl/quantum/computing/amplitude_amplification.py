"""General quantum amplitude amplification."""

from __future__ import annotations

import numpy as np


def _validate_state(state: np.ndarray) -> np.ndarray:
    """Return a validated, normalized-shape complex statevector."""
    vector = np.asarray(state, dtype=complex)

    if vector.ndim != 1:
        raise ValueError("State must be a one-dimensional vector.")

    if vector.size < 2 or vector.size & (vector.size - 1):
        raise ValueError("State dimension must be a power of two >= 2.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("State must contain only finite values.")

    norm = np.linalg.norm(vector)
    if not np.isclose(norm, 1.0, atol=1e-10):
        raise ValueError("Statevector must be normalized.")

    return vector.copy()


def _validate_marked_indices(
    marked_indices: list[int] | tuple[int, ...] | np.ndarray,
    dimension: int,
) -> tuple[int, ...]:
    """Validate and return unique marked basis-state indices."""
    indices = tuple(marked_indices)

    if not indices:
        raise ValueError("At least one marked index is required.")

    if any(
        isinstance(index, (bool, np.bool_))
        or not isinstance(index, (int, np.integer))
        for index in indices
    ):
        raise ValueError("Marked indices must be integers.")

    if any(index < 0 or index >= dimension for index in indices):
        raise ValueError("A marked index is outside the statevector.")

    if len(set(indices)) != len(indices):
        raise ValueError("Marked indices must be unique.")

    return indices


def build_phase_oracle(
    number_of_qubits: int,
    marked_indices: list[int] | tuple[int, ...],
) -> np.ndarray:
    """Build a diagonal oracle that flips marked-state phases."""
    if (
        isinstance(number_of_qubits, bool)
        or not isinstance(number_of_qubits, int)
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    dimension = 2**number_of_qubits
    indices = _validate_marked_indices(marked_indices, dimension)

    oracle = np.eye(dimension, dtype=complex)
    oracle[list(indices), list(indices)] = -1.0
    return oracle


def apply_phase_oracle(
    state: np.ndarray,
    marked_indices: list[int] | tuple[int, ...],
) -> np.ndarray:
    """Apply a phase flip to all marked basis states."""
    vector = _validate_state(state)
    indices = _validate_marked_indices(marked_indices, vector.size)

    result = vector.copy()
    result[list(indices)] *= -1
    return result


def build_reflection_operator(initial_state: np.ndarray) -> np.ndarray:
    """Build reflection about an arbitrary normalized initial state.

    R = 2 |psi><psi| - I
    """
    state = _validate_state(initial_state)
    identity = np.eye(state.size, dtype=complex)
    return 2.0 * np.outer(state, state.conj()) - identity


def apply_reflection(
    state: np.ndarray,
    initial_state: np.ndarray,
) -> np.ndarray:
    """Reflect a state about the supplied initial state."""
    vector = _validate_state(state)
    reference = _validate_state(initial_state)

    if vector.size != reference.size:
        raise ValueError("State and initial_state dimensions must match.")

    return 2.0 * reference * np.vdot(reference, vector) - vector


def _marked_probability(
    state: np.ndarray,
    marked_indices: tuple[int, ...],
) -> float:
    return float(np.sum(np.abs(state[list(marked_indices)]) ** 2))


def _optimal_iterations(marked_probability: float) -> int:
    """Estimate the iteration count that maximizes marked probability."""
    if marked_probability <= 0.0 or marked_probability >= 1.0:
        return 0

    theta = np.arcsin(np.sqrt(marked_probability))
    estimate = np.pi / (4.0 * theta) - 0.5
    return max(0, int(np.floor(estimate + 0.5)))


def amplitude_amplification(
    initial_state: np.ndarray,
    marked_indices: list[int] | tuple[int, ...],
    iterations: int | None = None,
) -> dict:
    """Amplify the total probability of marked basis states.

    Each iteration applies the phase oracle followed by reflection
    about the initial state:

        Q = (2|psi><psi| - I) O

    If iterations is None, an iteration count is estimated from the
    initial marked-state probability.
    """
    initial = _validate_state(initial_state)
    marked = _validate_marked_indices(marked_indices, initial.size)

    if iterations is not None:
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, (int, np.integer))
            or iterations < 0
        ):
            raise ValueError("iterations must be a non-negative integer.")

    initial_marked_probability = _marked_probability(initial, marked)

    if iterations is None:
        iterations = _optimal_iterations(initial_marked_probability)

    state = initial.copy()
    history = [state.copy()]

    for _ in range(iterations):
        state = apply_phase_oracle(state, marked)
        state = apply_reflection(state, initial)
        history.append(state.copy())

    probabilities = np.abs(state) ** 2

    return {
        "state": state,
        "probabilities": probabilities,
        "initial_probabilities": np.abs(initial) ** 2,
        "initial_marked_probability": initial_marked_probability,
        "marked_probability": _marked_probability(state, marked),
        "marked_indices": marked,
        "iterations": int(iterations),
        "history": history,
        "norm": float(np.linalg.norm(state)),
    }


def sample_amplified_state(
    probabilities: np.ndarray,
    shots: int = 1000,
    seed: int | None = None,
) -> dict[str, int]:
    """Sample computational-basis outcomes from a probability vector."""
    probs = np.asarray(probabilities, dtype=float)

    if probs.ndim != 1 or probs.size < 2:
        raise ValueError("probabilities must be a one-dimensional vector.")

    if probs.size & (probs.size - 1):
        raise ValueError("Probability-vector length must be a power of two.")

    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError("Probabilities must be finite and non-negative.")

    if not np.isclose(np.sum(probs), 1.0, atol=1e-10):
        raise ValueError("Probabilities must sum to one.")

    if (
        isinstance(shots, bool)
        or not isinstance(shots, (int, np.integer))
        or shots <= 0
    ):
        raise ValueError("shots must be a positive integer.")

    rng = np.random.default_rng(seed)
    outcomes = rng.choice(probs.size, size=shots, p=probs)
    width = int(np.log2(probs.size))

    counts: dict[str, int] = {}
    for outcome in outcomes:
        bitstring = format(int(outcome), f"0{width}b")
        counts[bitstring] = counts.get(bitstring, 0) + 1

    return counts


def run_amplitude_amplification(
    initial_state: np.ndarray,
    marked_indices: list[int] | tuple[int, ...],
    iterations: int | None = None,
    shots: int = 1000,
    seed: int | None = None,
) -> dict:
    """Run amplitude amplification and sample its final state."""
    result = amplitude_amplification(
        initial_state=initial_state,
        marked_indices=marked_indices,
        iterations=iterations,
    )
    result["counts"] = sample_amplified_state(
        result["probabilities"],
        shots=shots,
        seed=seed,
    )
    result["shots"] = shots
    return result