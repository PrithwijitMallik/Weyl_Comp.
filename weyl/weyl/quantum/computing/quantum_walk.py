
import numpy as np


def simulate_quantum_walk(
    number_of_steps=50,
    initial_position=0,
    initial_coin_state=None
):
    """
    Simulate a one-dimensional discrete-time quantum walk.

    Coin state:
        index 0 = Left
        index 1 = Right

    Returns the probability distribution and state at every step.
    """

    if (
        isinstance(number_of_steps, bool)
        or not isinstance(number_of_steps, (int, np.integer))
        or number_of_steps < 0
    ):
        raise ValueError("number_of_steps must be a non-negative integer")

    if (
        isinstance(initial_position, bool)
        or not isinstance(initial_position, (int, np.integer))
    ):
        raise ValueError("initial_position must be an integer")

    if initial_coin_state is None:
        initial_coin_state = np.array(
            [1, 1j],
            dtype=complex
        ) / np.sqrt(2)

    coin_state = np.asarray(
        initial_coin_state,
        dtype=complex
    )

    if coin_state.shape != (2,):
        raise ValueError("initial_coin_state must have two components")

    if not np.all(np.isfinite(coin_state)):
        raise ValueError("initial_coin_state must contain finite values")

    norm = np.linalg.norm(coin_state)

    if not np.isclose(norm, 1.0):
        raise ValueError("initial_coin_state must be normalized")

    # Hadamard coin operator
    hadamard = np.array([
        [1, 1],
        [1, -1]
    ], dtype=complex) / np.sqrt(2)

    # Position range expands by one site per step.
    positions = np.arange(
        initial_position - number_of_steps,
        initial_position + number_of_steps + 1
    )

    number_of_positions = len(positions)

    # State shape: (position, coin state)
    state = np.zeros(
        (number_of_positions, 2),
        dtype=complex
    )

    initial_index = number_of_steps
    state[initial_index] = coin_state

    probability_history = [
        np.sum(np.abs(state) ** 2, axis=1)
    ]

    state_history = [state.copy()]

    for _ in range(number_of_steps):

        # Apply Hadamard coin independently at each position.
        coin_applied = state @ hadamard.T

        # Conditional shift:
        # Left moves one position left.
        # Right moves one position right.
        new_state = np.zeros_like(state)

        new_state[:-1, 0] = coin_applied[1:, 0]
        new_state[1:, 1] = coin_applied[:-1, 1]

        state = new_state

        state_history.append(state.copy())

        probability_history.append(
            np.sum(np.abs(state) ** 2, axis=1)
        )

    return {
        "positions": positions,
        "probability_history": np.array(probability_history),
        "state_history": np.array(state_history),
        "final_state": state,
        "final_probabilities": probability_history[-1],
        "number_of_steps": number_of_steps,
        "initial_position": initial_position
    }
