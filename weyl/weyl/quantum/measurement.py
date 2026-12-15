
import numpy as np


def measurement_probabilities(state):
    """
    Calculate computational-basis measurement probabilities.

    The input state is normalized internally before probabilities
    are calculated.
    """

    state = np.asarray(state, dtype=complex)

    if state.ndim != 1 or state.size == 0:
        raise ValueError("State must be a non-empty vector.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    norm = np.linalg.norm(state)

    if norm == 0:
        raise ValueError("State cannot be the zero vector.")

    normalized_state = state / norm

    probabilities = np.abs(normalized_state) ** 2

    return probabilities


def measure_state(state, shots=1):
    """
    Perform repeated computational-basis measurements.

    Returns an array of integer outcome indices.
    """

    if (
        not isinstance(shots, int)
        or isinstance(shots, bool)
        or shots <= 0
    ):
        raise ValueError("Shots must be a positive integer.")

    probabilities = measurement_probabilities(state)

    outcomes = np.random.choice(
        len(probabilities),
        size=shots,
        p=probabilities
    )

    return outcomes
