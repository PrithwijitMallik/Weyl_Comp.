
import numpy as np


# Pauli operators
IDENTITY = np.eye(2, dtype=complex)

PAULI_X = np.array(
    [[0, 1],
     [1, 0]],
    dtype=complex
)

PAULI_Y = np.array(
    [[0, -1j],
     [1j, 0]],
    dtype=complex
)

PAULI_Z = np.array(
    [[1, 0],
     [0, -1]],
    dtype=complex
)

PAULI_OPERATORS = {
    "X": PAULI_X,
    "Y": PAULI_Y,
    "Z": PAULI_Z,
}


def validate_density_matrix(density_matrix, tolerance=1e-10):
    """
    Validate a single-qubit density matrix.

    A valid density matrix must be:
    - A non-empty square matrix
    - Finite
    - Hermitian
    - Positive semidefinite
    - Unit trace
    """

    density_matrix = np.asarray(density_matrix, dtype=complex)

    if density_matrix.shape != (2, 2):
        raise ValueError("Density matrix must have shape (2, 2).")

    if not np.all(np.isfinite(density_matrix)):
        raise ValueError("Density matrix must contain finite values.")

    if (
        not np.isscalar(tolerance)
        or not np.isreal(tolerance)
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Tolerance must be finite and positive.")

    if not np.allclose(
        density_matrix,
        density_matrix.conj().T,
        atol=tolerance
    ):
        raise ValueError("Density matrix must be Hermitian.")

    if not np.isclose(
        np.trace(density_matrix),
        1.0,
        atol=tolerance
    ):
        raise ValueError("Density matrix must have unit trace.")

    eigenvalues = np.linalg.eigvalsh(density_matrix)

    if np.min(eigenvalues) < -tolerance:
        raise ValueError("Density matrix must be positive semidefinite.")

    return True


def create_density_matrix(state_vector):
    """
    Construct a pure-state density matrix.

    rho = |psi><psi|
    """

    state_vector = np.asarray(state_vector, dtype=complex)

    if state_vector.ndim != 1 or state_vector.shape != (2,):
        raise ValueError("State vector must contain exactly two amplitudes.")

    if not np.all(np.isfinite(state_vector)):
        raise ValueError("State vector must contain finite values.")

    norm = np.linalg.norm(state_vector)

    if not np.isclose(norm, 1.0, atol=1e-10):
        raise ValueError("State vector must be normalized.")

    density_matrix = np.outer(
        state_vector,
        state_vector.conj()
    )

    validate_density_matrix(density_matrix)

    return density_matrix


def pauli_expectation(density_matrix, basis):
    """
    Calculate the expectation value of a Pauli operator.

    <P> = Tr(rho P)

    basis must be X, Y, or Z.
    """

    validate_density_matrix(density_matrix)

    basis = basis.upper()

    if basis not in PAULI_OPERATORS:
        raise ValueError("Basis must be X, Y, or Z.")

    operator = PAULI_OPERATORS[basis]

    expectation = np.trace(
        density_matrix @ operator
    )

    return float(np.real(expectation))


def simulate_pauli_measurements(
    density_matrix,
    shots=1000,
    seed=None
):
    """
    Simulate repeated measurements in the X, Y, and Z bases.

    Each measurement produces an outcome of either +1 or -1.

    Returns:
        Dictionary containing measurement outcomes for each basis.
    """

    validate_density_matrix(density_matrix)

    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)):
        raise ValueError("Shots must be a positive integer.")

    if shots <= 0:
        raise ValueError("Shots must be a positive integer.")

    if seed is not None and (
        isinstance(seed, bool)
        or not isinstance(seed, (int, np.integer))
    ):
        raise ValueError("Seed must be an integer or None.")

    rng = np.random.default_rng(seed)

    results = {}

    for basis in ("X", "Y", "Z"):

        expectation = pauli_expectation(
            density_matrix,
            basis
        )

        probability_plus = (1.0 + expectation) / 2.0

        plus_count = rng.binomial(
            shots,
            probability_plus
        )

        minus_count = shots - plus_count

        outcomes = np.concatenate((
            np.ones(plus_count, dtype=int),
            -np.ones(minus_count, dtype=int)
        ))

        rng.shuffle(outcomes)

        results[basis] = outcomes

    return results


def calculate_measurement_statistics(measurement_results):
    """
    Calculate measurement statistics from raw outcomes.

    Returns, for each basis:
        - Number of shots
        - Number of +1 outcomes
        - Number of -1 outcomes
        - Probability of +1
        - Probability of -1
        - Estimated expectation value
    """

    if not isinstance(measurement_results, dict):
        raise ValueError("Measurement results must be a dictionary.")

    statistics = {}

    for basis in ("X", "Y", "Z"):

        if basis not in measurement_results:
            raise ValueError(f"Missing measurement results for {basis}.")

        outcomes = np.asarray(measurement_results[basis])

        if outcomes.ndim != 1 or outcomes.size == 0:
            raise ValueError("Each basis must contain measurement outcomes.")

        if not np.all(np.isin(outcomes, (-1, 1))):
            raise ValueError("Measurement outcomes must be +1 or -1.")

        shots = len(outcomes)

        plus_count = int(np.count_nonzero(outcomes == 1))
        minus_count = int(np.count_nonzero(outcomes == -1))

        probability_plus = plus_count / shots
        probability_minus = minus_count / shots

        expectation = probability_plus - probability_minus

        statistics[basis] = {
            "shots": shots,
            "plus_count": plus_count,
            "minus_count": minus_count,
            "probability_plus": probability_plus,
            "probability_minus": probability_minus,
            "expectation": expectation,
        }

    return statistics


def reconstruct_density_matrix(expectation_values):
    """
    Reconstruct a single-qubit density matrix using linear inversion.

    rho = 1/2 (I + <X>X + <Y>Y + <Z>Z)

    Note:
    Finite-shot estimates can produce a matrix that is not
    positive semidefinite. This function does not apply
    physicality correction or maximum-likelihood estimation.
    """

    if not isinstance(expectation_values, dict):
        raise ValueError("Expectation values must be a dictionary.")

    for basis in ("X", "Y", "Z"):
        if basis not in expectation_values:
            raise ValueError(f"Missing expectation value for {basis}.")

    values = {}

    for basis in ("X", "Y", "Z"):
        value = expectation_values[basis]

        if (
            isinstance(value, (bool, np.bool_))
            or not np.isscalar(value)
            or not np.isreal(value)
            or not np.isfinite(value)
        ):
            raise ValueError(
                f"Expectation value for {basis} must be finite and real."
            )

        value = float(value)

        if not -1.0 <= value <= 1.0:
            raise ValueError(
                f"Expectation value for {basis} must be between -1 and 1."
            )

        values[basis] = value

    density_matrix = 0.5 * (
        IDENTITY
        + values["X"] * PAULI_X
        + values["Y"] * PAULI_Y
        + values["Z"] * PAULI_Z
    )

    return density_matrix


def reconstruct_from_measurements(measurement_results):
    """
    Reconstruct a density matrix directly from simulated or
    supplied measurement outcomes.

    Returns:
        A dictionary containing:
        - measurement statistics
        - estimated expectation values
        - reconstructed density matrix
    """

    statistics = calculate_measurement_statistics(
        measurement_results
    )

    expectation_values = {
        basis: statistics[basis]["expectation"]
        for basis in ("X", "Y", "Z")
    }

    density_matrix = reconstruct_density_matrix(
        expectation_values
    )

    return {
        "statistics": statistics,
        "expectation_values": expectation_values,
        "density_matrix": density_matrix,
    }
