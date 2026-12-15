import numpy as np

from .simulator import simulate_circuit


def measure_circuit(
    circuit,
    shots=1000,
    initial_state=None,
    seed=None
):
    """
    Simulate a quantum circuit and measure its final state.

    Returns a dictionary containing bitstrings and their counts.
    """

    if (
        not isinstance(shots, int)
        or isinstance(shots, bool)
        or shots <= 0
    ):
        raise ValueError("Shots must be a positive integer.")

    final_state = simulate_circuit(
        circuit,
        initial_state=initial_state
    )

    probabilities = np.abs(final_state) ** 2

    probabilities = probabilities / np.sum(probabilities)

    rng = np.random.default_rng(seed)

    outcomes = rng.choice(
        len(probabilities),
        size=shots,
        p=probabilities
    )

    counts = {}

    for outcome in outcomes:
        bitstring = format(
            outcome,
            f"0{circuit.number_of_qubits}b"
        )

        counts[bitstring] = counts.get(bitstring, 0) + 1

    return counts
