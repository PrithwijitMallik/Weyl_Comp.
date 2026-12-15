import numpy as np


def grover_oracle(number_of_qubits, marked_states):
    """
    Construct a Grover phase oracle.

    Parameters
    ----------
    number_of_qubits : int
        Number of qubits in the search register.

    marked_states : list or tuple of int
        Computational basis indices to mark.

    Returns
    -------
    numpy.ndarray
        Diagonal unitary oracle matrix.
    """

    if (
        isinstance(number_of_qubits, bool)
        or not isinstance(number_of_qubits, (int, np.integer))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    dimension = 2 ** number_of_qubits

    if not isinstance(marked_states, (list, tuple, set)):
        raise ValueError("marked_states must be a list, tuple, or set.")

    if len(marked_states) == 0:
        raise ValueError("At least one marked state is required.")

    for state in marked_states:
        if (
            isinstance(state, bool)
            or not isinstance(state, (int, np.integer))
            or state < 0
            or state >= dimension
        ):
            raise ValueError("Marked state index is outside the search space.")

    if len(set(marked_states)) != len(marked_states):
        raise ValueError("Marked states must be unique.")

    diagonal = np.ones(dimension, dtype=complex)

    for state in marked_states:
        diagonal[state] = -1

    return np.diag(diagonal)
def grover_diffusion(number_of_qubits):
    """
    Construct the Grover diffusion operator.

    Parameters
    ----------
    number_of_qubits : int
        Number of qubits in the search register.

    Returns
    -------
    numpy.ndarray
        Diffusion operator matrix.
    """

    if (
        isinstance(number_of_qubits, bool)
        or not isinstance(number_of_qubits, (int, np.integer))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    dimension = 2 ** number_of_qubits

    uniform_state = np.ones(dimension, dtype=complex) / np.sqrt(dimension)

    diffusion = (
        2 * np.outer(uniform_state, uniform_state.conj())
        - np.eye(dimension)
    )
    return diffusion
def grover_iteration(state, oracle, diffusion):
    """
    Apply one Grover iteration to a quantum state.

    Parameters
    ----------
    state : numpy.ndarray
        Input quantum state.

    oracle : numpy.ndarray
        Grover phase oracle.

    diffusion : numpy.ndarray
        Grover diffusion operator.

    Returns
    -------
    numpy.ndarray
        State after one Grover iteration.
    """

    state = np.asarray(state, dtype=complex)

    if state.ndim != 1 or state.size == 0:
        raise ValueError("State must be a non-empty one-dimensional array.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    dimension = state.size

    if not np.isclose(np.linalg.norm(state), 1.0):
        raise ValueError("Input state must be normalized.")

    if oracle.shape != (dimension, dimension):
        raise ValueError("Oracle dimension does not match state.")

    if diffusion.shape != (dimension, dimension):
        raise ValueError("Diffusion dimension does not match state.")

    if not np.allclose(oracle.conj().T @ oracle, np.eye(dimension)):
        raise ValueError("Oracle must be unitary.")

    if not np.allclose(
        diffusion.conj().T @ diffusion,
        np.eye(dimension),
    ):
        raise ValueError("Diffusion operator must be unitary.")

    return diffusion @ (oracle @ state)
def grover_search(number_of_qubits, marked_states, iterations=None):
    """
    Execute Grover's quantum search algorithm.

    Returns the final state, measurement probabilities,
    and algorithm configuration.
    """

    if (
        isinstance(number_of_qubits, bool)
        or not isinstance(number_of_qubits, (int, np.integer))
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    dimension = 2 ** number_of_qubits

    # Validate marked states by constructing the oracle.
    oracle = grover_oracle(number_of_qubits, marked_states)

    number_of_marked = len(marked_states)

    if number_of_marked >= dimension:
        raise ValueError("At least one unmarked state is required.")

    # Calculate the approximate optimal iteration count.
    if iterations is None:
        theta = np.arcsin(np.sqrt(number_of_marked / dimension))
        iterations = max(
            0,
            int(np.round(np.pi / (4 * theta) - 0.5)),
        )

    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, (int, np.integer))
        or iterations < 0
    ):
        raise ValueError("iterations must be a non-negative integer.")

    # Prepare the uniform superposition.
    state = np.ones(dimension, dtype=complex) / np.sqrt(dimension)

    # Construct the diffusion operator.
    diffusion = grover_diffusion(number_of_qubits)

    # Apply Grover iterations.
    for _ in range(iterations):
        state = grover_iteration(state, oracle, diffusion)

    probabilities = np.abs(state) ** 2

    return {
        "state": state,
        "probabilities": probabilities,
        "iterations": iterations,
        "number_of_qubits": number_of_qubits,
        "number_of_states": dimension,
        "marked_states": list(marked_states),
        "success_probability": float(
            np.sum(probabilities[list(marked_states)])
        ),
    }
