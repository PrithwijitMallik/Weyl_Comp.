
import numpy as np


def validate_hamiltonian(hamiltonian, tolerance=1e-10):
    """
    Validate a finite, square, Hermitian Hamiltonian matrix.
    """
    if not isinstance(tolerance, (int, float, np.integer, np.floating)):
        raise ValueError("tolerance must be a positive number.")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be a positive finite number.")

    try:
        matrix = np.asarray(hamiltonian, dtype=complex)
    except (TypeError, ValueError):
        raise ValueError("Hamiltonian must be a valid numeric matrix.") from None

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Hamiltonian must be a square matrix.")

    if matrix.shape[0] < 2:
        raise ValueError("Hamiltonian must have dimension at least 2.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Hamiltonian must contain only finite values.")

    if not np.allclose(
        matrix,
        matrix.conj().T,
        atol=tolerance,
        rtol=0.0,
    ):
        raise ValueError("Hamiltonian must be Hermitian.")

    return matrix.copy()


def _validate_time(time):
    if (
        not isinstance(time, (int, float, np.integer, np.floating))
        or isinstance(time, (bool, np.bool_))
    ):
        raise ValueError("time must be a finite real number.")

    if not np.isfinite(time):
        raise ValueError("time must be a finite real number.")

    return float(time)


def _validate_state(initial_state, dimension, tolerance=1e-10):
    try:
        state = np.asarray(initial_state, dtype=complex)
    except (TypeError, ValueError):
        raise ValueError("initial_state must be a valid numeric vector.") from None

    if state.ndim != 1 or state.size != dimension:
        raise ValueError(
            "initial_state dimension must match the Hamiltonian."
        )

    if not np.all(np.isfinite(state)):
        raise ValueError("initial_state must contain only finite values.")

    norm = np.linalg.norm(state)

    if not np.isclose(norm, 1.0, atol=tolerance, rtol=0.0):
        raise ValueError("initial_state must be normalized.")

    return state.copy()


def build_time_evolution_operator(hamiltonian, time):
    """
    Construct U(t) = exp(-i H t), using hbar = 1.

    The Hamiltonian must be Hermitian.
    """
    matrix = validate_hamiltonian(hamiltonian)
    t = _validate_time(time)

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    phases = np.exp(-1j * eigenvalues * t)

    unitary = (
        eigenvectors
        @ np.diag(phases)
        @ eigenvectors.conj().T
    )

    return unitary


def simulate_hamiltonian_evolution(
    hamiltonian,
    initial_state,
    time,
):
    """
    Evolve a normalized quantum state under a
    time-independent Hamiltonian.

    Natural units are used: hbar = 1.
    """
    matrix = validate_hamiltonian(hamiltonian)
    t = _validate_time(time)

    state = _validate_state(
        initial_state,
        matrix.shape[0],
    )

    unitary = build_time_evolution_operator(matrix, t)
    final_state = unitary @ state

    return {
        "state": final_state,
        "unitary": unitary,
        "hamiltonian": matrix,
        "initial_state": state,
        "time": t,
        "energy_expectation": calculate_energy_expectation(
            matrix,
            final_state,
        ),
        "energy_variance": calculate_energy_variance(
            matrix,
            final_state,
        ),
    }


def simulate_hamiltonian_evolution_steps(
    hamiltonian,
    initial_state,
    times,
):
    """
    Calculate quantum states at multiple time points.

    Each state is evolved directly from the original
    initial state, avoiding accumulated integration error.
    """
    matrix = validate_hamiltonian(hamiltonian)

    try:
        time_values = np.asarray(times, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("times must be a numeric sequence.") from None

    if time_values.ndim != 1 or time_values.size == 0:
        raise ValueError("times must be a non-empty one-dimensional sequence.")

    if not np.all(np.isfinite(time_values)):
        raise ValueError("times must contain only finite values.")

    state = _validate_state(
        initial_state,
        matrix.shape[0],
    )

    unitary = np.empty(
        (time_values.size, matrix.shape[0], matrix.shape[0]),
        dtype=complex,
    )

    states = np.empty(
        (time_values.size, matrix.shape[0]),
        dtype=complex,
    )

    energies = np.empty(time_values.size, dtype=float)
    variances = np.empty(time_values.size, dtype=float)

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    amplitudes = eigenvectors.conj().T @ state

    for index, time in enumerate(time_values):
        phases = np.exp(-1j * eigenvalues * time)

        evolved = eigenvectors @ (phases * amplitudes)

        states[index] = evolved

        unitary[index] = (
            eigenvectors
            @ np.diag(phases)
            @ eigenvectors.conj().T
        )

        energies[index] = calculate_energy_expectation(
            matrix,
            evolved,
        )

        variances[index] = calculate_energy_variance(
            matrix,
            evolved,
        )

    return {
        "times": time_values.copy(),
        "states": states,
        "unitaries": unitary,
        "energy_expectations": energies,
        "energy_variances": variances,
        "hamiltonian": matrix,
        "initial_state": state,
    }


def calculate_energy_expectation(hamiltonian, state):
    """
    Calculate <H> = <psi|H|psi>.
    """
    matrix = validate_hamiltonian(hamiltonian)
    vector = _validate_state(state, matrix.shape[0])

    expectation = np.vdot(vector, matrix @ vector)

    return float(np.real(expectation))


def calculate_energy_variance(hamiltonian, state):
    """
    Calculate energy variance:

        Var(H) = <H^2> - <H>^2
    """
    matrix = validate_hamiltonian(hamiltonian)
    vector = _validate_state(state, matrix.shape[0])

    expectation = calculate_energy_expectation(
        matrix,
        vector,
    )

    h_state = matrix @ vector

    second_moment = np.vdot(
        h_state,
        h_state,
    ).real

    variance = second_moment - expectation**2

    return float(max(0.0, variance))
