import numpy as np

from .circuits import QuantumCircuit
from .gates import is_unitary
from .simulator import simulate_circuit


def _validate_tolerance(tolerance):
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not isinstance(tolerance, (int, float, np.integer, np.floating))
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Tolerance must be a positive finite number.")

    return float(tolerance)


def _validate_circuit(circuit):
    if not isinstance(circuit, QuantumCircuit):
        raise ValueError("Input must be a QuantumCircuit.")

    if not isinstance(circuit.number_of_qubits, int):
        raise ValueError("Invalid circuit qubit count.")

    if circuit.number_of_qubits < 1:
        raise ValueError("Circuit must contain at least one qubit.")

    for operation in circuit.operations:
        if not isinstance(operation, (tuple, list)) or len(operation) != 3:
            raise ValueError("Invalid circuit operation.")

        operation_type, gate, targets = operation
        gate = np.asarray(gate, dtype=complex)

        if not np.all(np.isfinite(gate)):
            raise ValueError("Gate matrices must contain finite values.")

        if operation_type == "single":
            if (
                isinstance(targets, bool)
                or not isinstance(targets, (int, np.integer))
                or not 0 <= targets < circuit.number_of_qubits
            ):
                raise ValueError("Invalid single-qubit target.")

            if gate.shape != (2, 2) or not is_unitary(gate):
                raise ValueError("Invalid single-qubit unitary gate.")

        elif operation_type == "two":
            if (
                not isinstance(targets, (tuple, list))
                or len(targets) != 2
            ):
                raise ValueError("Invalid two-qubit targets.")

            first, second = targets

            if (
                isinstance(first, bool)
                or isinstance(second, bool)
                or not isinstance(first, (int, np.integer))
                or not isinstance(second, (int, np.integer))
                or first == second
                or not 0 <= first < circuit.number_of_qubits
                or not 0 <= second < circuit.number_of_qubits
            ):
                raise ValueError("Invalid two-qubit target indices.")

            if gate.shape != (4, 4) or not is_unitary(gate):
                raise ValueError("Invalid two-qubit unitary gate.")

        else:
            raise ValueError("Unknown circuit operation type.")


def _is_identity(gate, tolerance):
    identity = np.eye(gate.shape[0], dtype=complex)
    return np.allclose(gate, identity, atol=tolerance, rtol=0)


def _copy_operation(operation):
    operation_type, gate, targets = operation

    if operation_type == "single":
        return ("single", np.asarray(gate, dtype=complex).copy(), int(targets))

    return (
        "two",
        np.asarray(gate, dtype=complex).copy(),
        tuple(int(qubit) for qubit in targets),
    )


def optimize_circuit(circuit, tolerance=1e-10):
    """
    Optimize a circuit without modifying the original.

    Implemented transformations:
    - Remove identity gates.
    - Combine adjacent gates acting on the same target.
    - Cancel adjacent inverse gate pairs when their product is identity.

    Gate multiplication follows circuit execution order:
    if gate A is followed by gate B, the combined matrix is B @ A.

    Two-qubit gates are combined only when their ordered target tuples
    are identical.

    The optimizer does not commute gates or reorder operations.
    """
    _validate_circuit(circuit)
    tolerance = _validate_tolerance(tolerance)

    optimized = QuantumCircuit(circuit.number_of_qubits)
    stack = []

    for original_operation in circuit.operations:
        operation = _copy_operation(original_operation)

        operation_type, gate, targets = operation

        if _is_identity(gate, tolerance):
            continue

        if stack:
            previous_type, previous_gate, previous_targets = stack[-1]

            if (
                operation_type == previous_type
                and targets == previous_targets
            ):
                # Apply previous gate first, then current gate.
                combined_gate = gate @ previous_gate

                if _is_identity(combined_gate, tolerance):
                    stack.pop()
                else:
                    stack[-1] = (
                        operation_type,
                        combined_gate,
                        targets,
                    )

                continue

        stack.append(operation)

    for operation_type, gate, targets in stack:
        if operation_type == "single":
            optimized.add_single_qubit_gate(gate, targets)
        else:
            optimized.add_two_qubit_gate(gate, targets)

    return optimized


def _random_normalized_state(number_of_qubits, rng):
    dimension = 2 ** number_of_qubits

    state = (
        rng.normal(size=dimension)
        + 1j * rng.normal(size=dimension)
    )

    return state / np.linalg.norm(state)


def _states_equivalent(state_a, state_b, tolerance):
    """
    Compare states up to an unobservable global phase.
    """
    overlap = np.vdot(state_a, state_b)

    if abs(overlap) <= tolerance:
        return np.allclose(
            state_a,
            state_b,
            atol=tolerance,
            rtol=0,
        )

    phase = overlap / abs(overlap)

    return np.allclose(
        state_a,
        phase * state_b,
        atol=tolerance,
        rtol=0,
    )


def circuits_equivalent(
    circuit_a,
    circuit_b,
    tolerance=1e-9,
    trials=10,
    seed=42,
):
    """
    Numerically test whether two circuits produce equivalent states.

    Random normalized input states are used. Equivalence is tested
    up to global phase.

    This is a numerical check, not a formal proof.
    """
    _validate_circuit(circuit_a)
    _validate_circuit(circuit_b)

    tolerance = _validate_tolerance(tolerance)

    if circuit_a.number_of_qubits != circuit_b.number_of_qubits:
        raise ValueError("Circuits must have the same number of qubits.")

    if (
        isinstance(trials, (bool, np.bool_))
        or not isinstance(trials, (int, np.integer))
        or trials < 1
    ):
        raise ValueError("Trials must be a positive integer.")

    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
    ):
        raise ValueError("Seed must be an integer.")

    rng = np.random.default_rng(int(seed))

    number_of_qubits = circuit_a.number_of_qubits

    for _ in range(int(trials)):
        initial_state = _random_normalized_state(
            number_of_qubits,
            rng,
        )

        state_a = simulate_circuit(
            circuit_a,
            initial_state=initial_state,
        )

        state_b = simulate_circuit(
            circuit_b,
            initial_state=initial_state,
        )

        if not _states_equivalent(state_a, state_b, tolerance):
            return False

    return True


def _circuit_depth(circuit):
    """
    Calculate a greedy gate depth for the circuit's stored operations.
    """
    last_layer = {}
    depth = 0

    for operation_type, _, targets in circuit.operations:
        if operation_type == "single":
            qubits = (targets,)
        else:
            qubits = targets

        layer = max(
            [last_layer.get(qubit, 0) + 1 for qubit in qubits]
        )

        for qubit in qubits:
            last_layer[qubit] = layer

        depth = max(depth, layer)

    return depth


def compare_circuit_optimization(original, optimized=None):
    """
    Compare operation counts and circuit depth before and after
    optimization.

    If optimized is omitted, it is generated automatically.
    """
    _validate_circuit(original)

    if optimized is None:
        optimized = optimize_circuit(original)
    else:
        _validate_circuit(optimized)

    if original.number_of_qubits != optimized.number_of_qubits:
        raise ValueError("Circuits must have the same number of qubits.")

    original_count = len(original.operations)
    optimized_count = len(optimized.operations)

    removed = original_count - optimized_count

    reduction = (
        100.0 * removed / original_count
        if original_count
        else 0.0
    )

    return {
        "number_of_qubits": original.number_of_qubits,
        "operations_before": original_count,
        "operations_after": optimized_count,
        "operations_removed": removed,
        "operation_reduction_percent": reduction,
        "depth_before": _circuit_depth(original),
        "depth_after": _circuit_depth(optimized),
        "original_circuit": original,
        "optimized_circuit": optimized,
    }