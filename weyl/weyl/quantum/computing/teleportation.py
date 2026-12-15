import numpy as np
from .gates import HADAMARD, PAULI_X, PAULI_Z
from .multi_qubit_gates import CNOT
from .simulator import apply_single_qubit_gate, apply_two_qubit_gate

def prepare_teleportation_state(input_state):
    """
    Prepare the initial three-qubit state for quantum teleportation.

    Qubit 0: Alice's input state.
    Qubit 1: Alice's Bell-pair qubit.
    Qubit 2: Bob's Bell-pair qubit.
    """

    input_state = np.asarray(input_state, dtype=complex)

    if input_state.shape != (2,):
        raise ValueError("Input state must contain exactly two amplitudes.")

    if not np.all(np.isfinite(input_state)):
        raise ValueError("Input state must contain finite amplitudes.")

    if not np.isclose(np.linalg.norm(input_state), 1.0):
        raise ValueError("Input state must be normalized.")

    zero_state = np.array([1, 0], dtype=complex)

    initial_state = np.kron(
        np.kron(input_state, zero_state),
        zero_state,
    )

    return initial_state
def prepare_bell_pair(state):
    """
    Prepare a Bell pair between qubits 1 and 2.

    Qubit 0 is left unchanged.
    """

    state = apply_single_qubit_gate(
        HADAMARD,
        state,
        target_qubit=1,
        number_of_qubits=3,
    )

    state = apply_two_qubit_gate(
        CNOT,
        state,
        target_qubits=(1, 2),
        number_of_qubits=3,
    )

    return state
def apply_alice_operations(state):
    """
    Apply Alice's CNOT and Hadamard operations.

    Qubit 0: Alice's input qubit.
    Qubit 1: Alice's Bell-pair qubit.
    Qubit 2: Bob's Bell-pair qubit.
    """

    state = apply_two_qubit_gate(
        CNOT,
        state,
        target_qubits=(0, 1),
        number_of_qubits=3,
    )

    state = apply_single_qubit_gate(
        HADAMARD,
        state,
        target_qubit=0,
        number_of_qubits=3,
    )

    return state
def measure_alice_qubits(state, seed=None):
    """
    Measure Alice's qubits 0 and 1.

    Returns:
        collapsed_state: Normalized post-measurement state.
        measurement_bits: Tuple containing Alice's two classical bits.
    """

    state = np.asarray(state, dtype=complex)

    if state.shape != (8,):
        raise ValueError("Three-qubit state must contain 8 amplitudes.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite amplitudes.")

    if not np.isclose(np.linalg.norm(state), 1.0):
        raise ValueError("State must be normalized.")

    # Arrange amplitudes by qubits 0, 1, and 2.
    tensor_state = state.reshape(2, 2, 2)

    # Calculate probabilities for Alice's four possible outcomes.
    probabilities = np.sum(
        np.abs(tensor_state) ** 2,
        axis=2,
    ).reshape(4)

    probabilities = probabilities / probabilities.sum()

    # Sample one measurement outcome.
    rng = np.random.default_rng(seed)

    outcome = rng.choice(4, p=probabilities)

    first_bit = outcome // 2
    second_bit = outcome % 2

    # Collapse the state onto the measured outcome.
    collapsed_tensor = np.zeros_like(tensor_state)

    collapsed_tensor[first_bit, second_bit, :] = (
        tensor_state[first_bit, second_bit, :]
    )

    collapsed_state = collapsed_tensor.reshape(8)

    # Normalize the post-measurement state.
    collapsed_state = collapsed_state / np.linalg.norm(collapsed_state)

    return collapsed_state, (first_bit, second_bit)
def apply_bob_corrections(state, measurement_bits):
    """
    Apply conditional correction gates to Bob's qubit.

    measurement_bits contains Alice's two classical bits:
        First bit: controls the Z correction.
        Second bit: controls the X correction.
    """

    if (
        not isinstance(measurement_bits, (tuple, list))
        or len(measurement_bits) != 2
        or any(
            not isinstance(bit, (int, np.integer))
            or isinstance(bit, (bool, np.bool_))
            or bit not in (0, 1)
            for bit in measurement_bits
        )
    ):
        raise ValueError("Measurement bits must be two binary integers.")

    first_bit, second_bit = measurement_bits

    # Apply Z if Alice's first measurement bit is 1.
    if first_bit == 1:
        state = apply_single_qubit_gate(
            PAULI_Z,
            state,
            target_qubit=2,
            number_of_qubits=3,
        )

    # Apply X if Alice's second measurement bit is 1.
    if second_bit == 1:
        state = apply_single_qubit_gate(
            PAULI_X,
            state,
            target_qubit=2,
            number_of_qubits=3,
        )

    return state
def teleport_state(input_state, seed=None):
    """
    Teleport an arbitrary single-qubit state from Alice to Bob.

    Returns:
        bob_state: The final state of Bob's qubit.
        measurement_bits: Alice's two measurement results.
    """

    # Step 1: Prepare the initial three-qubit state.
    state = prepare_teleportation_state(input_state)

    # Step 2: Create the shared Bell pair.
    state = prepare_bell_pair(state)

    # Step 3: Alice performs her quantum operations.
    state = apply_alice_operations(state)

    # Step 4: Alice measures her two qubits.
    state, measurement_bits = measure_alice_qubits(
        state,
        seed=seed,
    )

    # Step 5: Bob applies the required corrections.
    state = apply_bob_corrections(
        state,
        measurement_bits,
    )

    # Step 6: Extract Bob's corrected qubit state.
    tensor_state = state.reshape(2, 2, 2)

    first_bit, second_bit = measurement_bits

    bob_state = tensor_state[first_bit, second_bit, :]

    # Normalize Bob's final state.
    bob_state = bob_state / np.linalg.norm(bob_state)

    return bob_state, measurement_bits