
import itertools
import numpy as np


# Single-qubit Pauli operators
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
    "I": IDENTITY,
    "X": PAULI_X,
    "Y": PAULI_Y,
    "Z": PAULI_Z,
}

# Columns are the +1 and -1 eigenvectors
# of the corresponding Pauli operator.
MEASUREMENT_BASES = {
    "X": np.array(
        [[1, 1],
         [1, -1]],
        dtype=complex
    ) / np.sqrt(2),

    "Y": np.array(
        [[1, 1],
         [1j, -1j]],
        dtype=complex
    ) / np.sqrt(2),

    "Z": IDENTITY,
}


def _validate_tolerance(tolerance):
    """Validate a numerical tolerance."""

    if (
        isinstance(tolerance, (bool, np.bool_))
        or not np.isscalar(tolerance)
        or not np.isreal(tolerance)
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Tolerance must be finite and positive.")


def _validate_number_of_qubits(number_of_qubits):
    """Validate a positive integer number of qubits."""

    if (
        isinstance(number_of_qubits, (bool, np.bool_))
        or not isinstance(number_of_qubits, (int, np.integer))
        or number_of_qubits < 1
    ):
        raise ValueError("Number of qubits must be a positive integer.")


def _kron_all(operators):
    """Calculate the Kronecker product of a sequence of operators."""

    result = np.asarray(operators[0], dtype=complex)

    for operator in operators[1:]:
        result = np.kron(result, operator)

    return result


def _validate_basis_string(basis, number_of_qubits=None):
    """Validate a measurement setting such as XX, XY, or ZYX."""

    if not isinstance(basis, str):
        raise ValueError("Measurement basis must be a string.")

    basis = basis.upper()

    if not basis or any(axis not in ("X", "Y", "Z") for axis in basis):
        raise ValueError("Basis must contain only X, Y, and Z.")

    if (
        number_of_qubits is not None
        and len(basis) != number_of_qubits
    ):
        raise ValueError("Basis length must equal the number of qubits.")

    return basis


def _validate_pauli_string(pauli_string, number_of_qubits=None):
    """Validate a Pauli string such as XIX, XYZ, or ZZI."""

    if not isinstance(pauli_string, str):
        raise ValueError("Pauli string must be a string.")

    pauli_string = pauli_string.upper()

    if not pauli_string or any(
        operator not in PAULI_OPERATORS
        for operator in pauli_string
    ):
        raise ValueError("Pauli string must contain only I, X, Y, and Z.")

    if (
        number_of_qubits is not None
        and len(pauli_string) != number_of_qubits
    ):
        raise ValueError("Pauli string length must equal the number of qubits.")

    return pauli_string


def validate_multi_qubit_density_matrix(
    density_matrix,
    tolerance=1e-10
):
    """
    Validate a multi-qubit density matrix.

    The matrix dimension must be 2**n by 2**n.

    Checks:
    - Square power-of-two dimension
    - Finite entries
    - Hermiticity
    - Unit trace
    - Positive semidefiniteness
    """

    _validate_tolerance(tolerance)

    density_matrix = np.asarray(density_matrix, dtype=complex)

    if density_matrix.ndim != 2:
        raise ValueError("Density matrix must be two-dimensional.")

    rows, columns = density_matrix.shape

    if rows != columns or rows < 2:
        raise ValueError("Density matrix must be square and non-empty.")

    if rows & (rows - 1):
        raise ValueError(
            "Density matrix dimension must be a power of two."
        )

    if not np.all(np.isfinite(density_matrix)):
        raise ValueError("Density matrix must contain finite values.")

    if not np.allclose(
        density_matrix,
        density_matrix.conj().T,
        atol=tolerance,
        rtol=0
    ):
        raise ValueError("Density matrix must be Hermitian.")

    if not np.isclose(
        np.trace(density_matrix),
        1.0,
        atol=tolerance,
        rtol=0
    ):
        raise ValueError("Density matrix must have unit trace.")

    eigenvalues = np.linalg.eigvalsh(density_matrix)

    if np.min(eigenvalues) < -tolerance:
        raise ValueError(
            "Density matrix must be positive semidefinite."
        )

    return True


def create_multi_qubit_density_matrix(state_vector):
    """
    Construct a pure-state density matrix.

    rho = |psi><psi|

    State-vector length must be a power of two.
    """

    state_vector = np.asarray(state_vector, dtype=complex)

    if state_vector.ndim != 1 or state_vector.size < 2:
        raise ValueError("State vector must be one-dimensional and non-empty.")

    dimension = state_vector.size

    if dimension & (dimension - 1):
        raise ValueError(
            "State vector length must be a power of two."
        )

    if not np.all(np.isfinite(state_vector)):
        raise ValueError("State vector must contain finite values.")

    if not np.isclose(
        np.linalg.norm(state_vector),
        1.0,
        atol=1e-10
    ):
        raise ValueError("State vector must be normalized.")

    density_matrix = np.outer(
        state_vector,
        state_vector.conj()
    )

    validate_multi_qubit_density_matrix(density_matrix)

    return density_matrix


def multi_qubit_pauli_operator(pauli_string):
    """
    Construct a tensor-product Pauli operator.

    Example:
        "XZ" produces X tensor Z.
    """

    pauli_string = _validate_pauli_string(pauli_string)

    operators = [
        PAULI_OPERATORS[letter]
        for letter in pauli_string
    ]

    return _kron_all(operators)


def multi_qubit_pauli_expectation(
    density_matrix,
    pauli_string
):
    """
    Calculate the expectation value of a Pauli string.

    <P> = Tr(rho P)
    """

    validate_multi_qubit_density_matrix(density_matrix)

    density_matrix = np.asarray(density_matrix, dtype=complex)

    number_of_qubits = int(np.log2(density_matrix.shape[0]))

    pauli_string = _validate_pauli_string(
        pauli_string,
        number_of_qubits
    )

    operator = multi_qubit_pauli_operator(pauli_string)

    expectation = np.trace(density_matrix @ operator)

    return float(np.real(expectation))


def generate_measurement_settings(number_of_qubits):
    """
    Generate all 3**n Pauli measurement settings.

    For two qubits:
        XX, XY, XZ, YX, YY, YZ, ZX, ZY, ZZ
    """

    _validate_number_of_qubits(number_of_qubits)

    return [
        "".join(setting)
        for setting in itertools.product(
            ("X", "Y", "Z"),
            repeat=number_of_qubits
        )
    ]


def simulate_multi_qubit_measurements(
    density_matrix,
    shots=1000,
    seed=None
):
    """
    Simulate measurements in all 3**n local Pauli settings.

    Each measurement returns one +1 or -1 outcome per qubit.

    Returns:
        Dictionary mapping basis settings to arrays
        with shape (shots, number_of_qubits).

    Qubit ordering follows the tensor-product convention:
    the first character is the leftmost tensor factor.
    """

    validate_multi_qubit_density_matrix(density_matrix)

    if (
        isinstance(shots, (bool, np.bool_))
        or not isinstance(shots, (int, np.integer))
        or shots <= 0
    ):
        raise ValueError("Shots must be a positive integer.")

    if seed is not None and (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
    ):
        raise ValueError("Seed must be an integer or None.")

    density_matrix = np.asarray(density_matrix, dtype=complex)

    dimension = density_matrix.shape[0]
    number_of_qubits = int(np.log2(dimension))

    rng = np.random.default_rng(seed)

    settings = generate_measurement_settings(number_of_qubits)

    results = {}

    for setting in settings:

        local_basis_matrices = [
            MEASUREMENT_BASES[axis]
            for axis in setting
        ]

        basis_transform = _kron_all(local_basis_matrices)

        transformed_density = (
            basis_transform.conj().T
            @ density_matrix
            @ basis_transform
        )

        probabilities = np.real(np.diag(transformed_density))

        if np.min(probabilities) < -1e-10:
            raise ValueError(
                "Invalid measurement probabilities encountered."
            )

        probabilities = np.clip(probabilities, 0.0, None)

        probability_sum = np.sum(probabilities)

        if not np.isfinite(probability_sum) or probability_sum <= 0:
            raise ValueError("Invalid measurement probability distribution.")

        probabilities = probabilities / probability_sum

        sampled_indices = rng.choice(
            dimension,
            size=shots,
            p=probabilities
        )

        bit_positions = np.arange(number_of_qubits - 1, -1, -1)

        bits = (
            sampled_indices[:, None] >> bit_positions
        ) & 1

        outcomes = 1 - 2 * bits

        results[setting] = outcomes.astype(int)

    return results


def calculate_multi_qubit_measurement_statistics(measurement_results):
    """
    Calculate measurement statistics for each setting.

    Returns:
        Number of shots
        Outcome frequency distribution
        Mean result for each qubit
    """

    if not isinstance(measurement_results, dict):
        raise ValueError("Measurement results must be a dictionary.")

    if not measurement_results:
        raise ValueError("Measurement results cannot be empty.")

    statistics = {}
    expected_number_of_qubits = None

    for setting, outcomes in measurement_results.items():

        setting = _validate_basis_string(setting)

        outcomes = np.asarray(outcomes)

        if outcomes.ndim != 2 or outcomes.shape[0] == 0:
            raise ValueError(
                "Each outcome array must be non-empty and two-dimensional."
            )

        shots, number_of_qubits = outcomes.shape

        if number_of_qubits != len(setting):
            raise ValueError(
                "Outcome array width must match its basis setting."
            )

        if expected_number_of_qubits is None:
            expected_number_of_qubits = number_of_qubits
        elif number_of_qubits != expected_number_of_qubits:
            raise ValueError(
                "All measurement settings must use the same qubit count."
            )

        if not np.all(np.isin(outcomes, (-1, 1))):
            raise ValueError("Outcomes must be +1 or -1.")

        # Convert each row to a binary outcome label.
        bit_values = (1 - outcomes.astype(int)) // 2

        labels = [
            "".join(str(bit) for bit in row)
            for row in bit_values
        ]

        unique_labels, counts = np.unique(
            labels,
            return_counts=True
        )

        frequencies = {
            label: int(count)
            for label, count in zip(unique_labels, counts)
        }

        statistics[setting] = {
            "shots": int(shots),
            "outcome_counts": frequencies,
            "qubit_expectations": np.mean(
                outcomes,
                axis=0
            ),
        }

    return statistics


def reconstruct_multi_qubit_density_matrix(expectation_values):
    """
    Reconstruct an n-qubit density matrix using Pauli expansion.

    rho = (1 / 2**n) * sum_P [ <P> P ]

    The sum covers every Pauli string containing I, X, Y, Z.

    The identity-string expectation is exactly one.

    All non-identity expectation values must be supplied.

    Linear inversion does not guarantee a positive
    semidefinite result for finite-shot data.
    """

    if not isinstance(expectation_values, dict):
        raise ValueError("Expectation values must be a dictionary.")

    if not expectation_values:
        raise ValueError("Expectation values cannot be empty.")

    normalized_values = {}

    for pauli_string, value in expectation_values.items():

        pauli_string = _validate_pauli_string(pauli_string)

        if (
            isinstance(value, (bool, np.bool_))
            or not np.isscalar(value)
            or not np.isreal(value)
            or not np.isfinite(value)
        ):
            raise ValueError(
                "Expectation values must be finite real numbers."
            )

        value = float(value)

        if not -1.0 <= value <= 1.0:
            raise ValueError(
                "Pauli expectation values must lie between -1 and 1."
            )

        if set(pauli_string) == {"I"}:
            if not np.isclose(value, 1.0, atol=1e-10):
                raise ValueError(
                    "Identity expectation value must equal one."
                )

        normalized_values[pauli_string] = value

    number_of_qubits = len(next(iter(normalized_values)))

    if any(
        len(pauli_string) != number_of_qubits
        for pauli_string in normalized_values
    ):
        raise ValueError(
            "All Pauli strings must have equal length."
        )

    dimension = 2 ** number_of_qubits

    reconstructed = np.zeros(
        (dimension, dimension),
        dtype=complex
    )

    pauli_strings = (
        "".join(operators)
        for operators in itertools.product(
            ("I", "X", "Y", "Z"),
            repeat=number_of_qubits
        )
    )

    for pauli_string in pauli_strings:

        if pauli_string not in normalized_values:
            raise ValueError(
                f"Missing expectation value for {pauli_string}."
            )

        operator = multi_qubit_pauli_operator(pauli_string)

        reconstructed += (
            normalized_values[pauli_string] * operator
        )

    reconstructed /= dimension

    return reconstructed


def reconstruct_multi_qubit_from_measurements(measurement_results):
    """
    Perform complete multi-qubit linear-inversion tomography.

    Steps:
        1. Calculate measurement statistics.
        2. Estimate every Pauli-string expectation value.
        3. Reconstruct the density matrix.

    Returns:
        statistics
        expectation_values
        density_matrix
    """

    statistics = calculate_multi_qubit_measurement_statistics(
        measurement_results
    )

    number_of_qubits = len(next(iter(statistics)))

    if any(
        len(setting) != number_of_qubits
        for setting in statistics
    ):
        raise ValueError(
            "All measurement settings must have the same length."
        )

    required_settings = set(
        generate_measurement_settings(number_of_qubits)
    )

    if set(statistics) != required_settings:
        raise ValueError(
            "Complete tomography requires all 3**n measurement settings."
        )

    expectation_values = {
        "I" * number_of_qubits: 1.0
    }

    for pauli_tuple in itertools.product(
        ("I", "X", "Y", "Z"),
        repeat=number_of_qubits
    ):

        pauli_string = "".join(pauli_tuple)

        if set(pauli_string) == {"I"}:
            continue

        # Identity positions can be measured in X.
        # Their outcomes are excluded from the product.
        measurement_setting = "".join(
            "X" if operator == "I" else operator
            for operator in pauli_string
        )

        outcomes = np.asarray(
            measurement_results[measurement_setting]
        )

        selected_positions = [
            index
            for index, operator in enumerate(pauli_string)
            if operator != "I"
        ]

        products = np.prod(
            outcomes[:, selected_positions],
            axis=1
        )

        expectation_values[pauli_string] = float(
            np.mean(products)
        )

    density_matrix = reconstruct_multi_qubit_density_matrix(
        expectation_values
    )

    return {
        "statistics": statistics,
        "expectation_values": expectation_values,
        "density_matrix": density_matrix,
    }

