
"""Dependency-aware scheduling of quantum circuit operations."""

import numpy as np

from .circuits import QuantumCircuit
from .gates import is_unitary
from .circuit_optimization import circuits_equivalent


def _validate_circuit(circuit):
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a QuantumCircuit instance.")

    if (
        not isinstance(circuit.number_of_qubits, int)
        or isinstance(circuit.number_of_qubits, bool)
        or circuit.number_of_qubits < 1
    ):
        raise ValueError("Circuit must contain at least one qubit.")

    if not isinstance(circuit.operations, list):
        raise TypeError("circuit.operations must be a list.")


def _validate_operation(operation, number_of_qubits):
    if not isinstance(operation, tuple) or len(operation) != 3:
        raise ValueError("Each operation must be a three-item tuple.")

    kind, gate, targets = operation
    gate = np.asarray(gate, dtype=complex)

    if not np.all(np.isfinite(gate)):
        raise ValueError("Gate matrix must contain finite values.")

    if kind == "single":
        if (
            not isinstance(targets, (int, np.integer))
            or isinstance(targets, (bool, np.bool_))
        ):
            raise ValueError("Single-qubit target must be an integer.")

        if not 0 <= targets < number_of_qubits:
            raise ValueError("Single-qubit target is outside the circuit.")

        if gate.shape != (2, 2):
            raise ValueError("Single-qubit gate must be a 2x2 matrix.")

        qubits = (int(targets),)

    elif kind == "two":
        if not isinstance(targets, (tuple, list)) or len(targets) != 2:
            raise ValueError("Two-qubit operation needs two targets.")

        if not all(
            isinstance(q, (int, np.integer))
            and not isinstance(q, (bool, np.bool_))
            for q in targets
        ):
            raise ValueError("Two-qubit targets must be integers.")

        first, second = (int(q) for q in targets)

        if first == second:
            raise ValueError("Two-qubit operation needs distinct targets.")

        if not (
            0 <= first < number_of_qubits
            and 0 <= second < number_of_qubits
        ):
            raise ValueError("Two-qubit target is outside the circuit.")

        if gate.shape != (4, 4):
            raise ValueError("Two-qubit gate must be a 4x4 matrix.")

        qubits = (first, second)

    else:
        raise ValueError(f"Unsupported operation type: {kind}")

    if not is_unitary(gate):
        raise ValueError("Gate matrix must be unitary.")

    return kind, gate.copy(), qubits


def _operation_qubits(operation):
    """Return the qubits used by an operation."""
    kind, _, targets = operation

    if kind == "single":
        return (targets,)

    return tuple(targets)



def schedule_circuit(circuit, verify=True, tolerance=1e-9):
    """
    Schedule gates into parallel layers using ASAP scheduling.

    Gates in the same layer must act on disjoint qubits.
    The relative order of operations sharing a qubit is preserved.

    Returns:
        A list of layers. Each layer is a list of operation tuples.
    """
    _validate_circuit(circuit)

    if not isinstance(verify, bool):
        raise TypeError("verify must be a boolean.")

    if (
        not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("tolerance must be a positive finite number.")

    number_of_qubits = circuit.number_of_qubits
    last_layer = [-1] * number_of_qubits
    layers = []

    for operation in circuit.operations:
        kind, gate, targets = _validate_operation(
            operation,
            number_of_qubits,
        )

        if kind == "single":
            qubits = targets
            stored_targets = targets[0]
        else:
            qubits = targets
            stored_targets = targets

        layer_index = max(last_layer[q] for q in qubits) + 1

        while len(layers) <= layer_index:
            layers.append([])

        layers[layer_index].append(
            (kind, gate.copy(), stored_targets)
        )

        for qubit in qubits:
            last_layer[qubit] = layer_index

    if verify:
        scheduled = flatten_schedule(
            layers,
            number_of_qubits,
        )

        if not circuits_equivalent(
            circuit,
            scheduled,
            tolerance=tolerance,
            trials=10,
            seed=42,
        ):
            raise RuntimeError(
                "Scheduled circuit failed numerical equivalence verification."
            )

    return layers

def flatten_schedule(layers, number_of_qubits):
    """Convert scheduled layers back into a QuantumCircuit."""
    if (
        not isinstance(number_of_qubits, int)
        or isinstance(number_of_qubits, bool)
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    if not isinstance(layers, (list, tuple)):
        raise TypeError("layers must be a list or tuple.")

    circuit = QuantumCircuit(number_of_qubits)

    for layer in layers:
        if not isinstance(layer, (list, tuple)):
            raise TypeError("Each layer must be a list or tuple.")

        for operation in layer:
            kind, gate, qubits = _validate_operation(
                operation,
                number_of_qubits,
            )

            if kind == "single":
                circuit.operations.append(
                    (kind, gate, qubits[0])
                )
            else:
                circuit.operations.append(
                    (kind, gate, tuple(qubits))
                )

    return circuit


def validate_schedule(layers, number_of_qubits):
    """
    Check that a schedule has valid operations and no qubit conflicts
    within any layer.
    """
    if (
        not isinstance(number_of_qubits, int)
        or isinstance(number_of_qubits, bool)
        or number_of_qubits < 1
    ):
        raise ValueError("number_of_qubits must be a positive integer.")

    if not isinstance(layers, (list, tuple)):
        raise TypeError("layers must be a list or tuple.")

    for layer in layers:
        if not isinstance(layer, (list, tuple)):
            raise TypeError("Each layer must be a list or tuple.")

        occupied = set()

        for operation in layer:
            normalized = _validate_operation(
                operation,
                number_of_qubits,
            )

            qubits = set(_operation_qubits(normalized))

            if occupied.intersection(qubits):
                return False

            occupied.update(qubits)

    return True


def scheduled_circuit_depth(layers):
    """Return the number of scheduled layers."""
    if not isinstance(layers, (list, tuple)):
        raise TypeError("layers must be a list or tuple.")

    return len(layers)


def compare_scheduling_resources(circuit, layers=None):
    """Compare serial operation depth with scheduled parallel depth."""
    _validate_circuit(circuit)

    if layers is None:
        layers = schedule_circuit(circuit)

    if not validate_schedule(layers, circuit.number_of_qubits):
        raise ValueError("Invalid schedule: conflicting operations detected.")

    operation_count = len(circuit.operations)
    serial_depth = operation_count
    parallel_depth = scheduled_circuit_depth(layers)

    reduction = (
        100.0 * (serial_depth - parallel_depth) / serial_depth
        if serial_depth
        else 0.0
    )

    return {
        "number_of_qubits": circuit.number_of_qubits,
        "operation_count": operation_count,
        "serial_depth": serial_depth,
        "scheduled_depth": parallel_depth,
        "depth_reduction": serial_depth - parallel_depth,
        "depth_reduction_percent": reduction,
        "parallelism_factor": (
            serial_depth / parallel_depth
            if parallel_depth
            else 0.0
        ),
    }
