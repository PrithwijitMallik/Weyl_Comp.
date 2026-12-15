
"""
Quantum Resource Estimation
===========================

Tools for estimating quantum circuit resources.

Provides:
- Gate counts by operation type
- Circuit depth estimates
- Qubit requirements
- Statevector memory estimates
- Measurement and shot estimates
- Qubit-scaling estimates
- Comparisons between circuits

These are analytical estimates. They do not predict actual
hardware runtime, hardware availability, or physical error rates.
"""

import math
import numpy as np

_MEASUREMENT_NAMES = {
    "MEASURE",
    "MEASUREMENT",
    "MEASURE_Z",
    "MEASURE_ALL",
    "READOUT",
}

_GATE_NAME_KEYS = ("gate", "name", "label", "type", "operation")
_QUBIT_KEYS = ("qubits", "targets", "target", "qubit", "wires")

def _validate_nonnegative_integer(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 0
    ):
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)

def _validate_positive_integer(value, name):
    result = _validate_nonnegative_integer(value, name)
    if result == 0:
        raise ValueError(f"{name} must be a positive integer")
    return result

def _validate_qubit_indices(qubits):
    if qubits is None:
        return None

    if isinstance(qubits, (int, np.integer)) and not isinstance(
        qubits, (bool, np.bool_)
    ):
        values = [int(qubits)]
    else:
        try:
            values = list(qubits)
        except TypeError as exc:
            raise ValueError("Qubit targets must be indices or an iterable") from exc

    if not values:
        raise ValueError("An operation cannot target an empty qubit collection")

    normalized = []

    for qubit in values:
        if (
            isinstance(qubit, (bool, np.bool_))
            or not isinstance(qubit, (int, np.integer))
            or qubit < 0
        ):
            raise ValueError("Qubit indices must be nonnegative integers")

        normalized.append(int(qubit))

    if len(set(normalized)) != len(normalized):
        raise ValueError("An operation cannot target the same qubit twice")

    return tuple(normalized)

def _get_operations(circuit_or_operations):
    if hasattr(circuit_or_operations, "operations"):
        operations = circuit_or_operations.operations
    else:
        operations = circuit_or_operations

    if operations is None:
        raise ValueError("Circuit operations cannot be None")

    try:
        return list(operations)
    except TypeError as exc:
        raise ValueError(
            "Provide a circuit with an operations collection or an operation list"
        ) from exc

def _get_circuit_qubit_count(circuit, explicit_count=None):
    if explicit_count is not None:
        return _validate_positive_integer(
            explicit_count,
            "number_of_qubits",
        )

    for attribute in ("number_of_qubits", "num_qubits", "n_qubits"):
        if hasattr(circuit, attribute):
            value = getattr(circuit, attribute)
            if value is not None:
                return _validate_positive_integer(value, attribute)

    return None

def _matrix_gate_name(matrix):
    """Identify common gates from their numerical matrix representation."""
    try:
        array = np.asarray(matrix, dtype=complex)
    except (TypeError, ValueError):
        return None

    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        return None

    candidates = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
        "H": np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
        "S": np.array([[1, 0], [0, 1j]], dtype=complex),
    }

    for name, candidate in candidates.items():
        if array.shape == candidate.shape and np.allclose(array, candidate):
            return name

    dimension = array.shape[0]

    if dimension > 0 and dimension & (dimension - 1) == 0:
        arity = int(math.log2(dimension))
        return f"CUSTOM_{arity}Q"

    return "CUSTOM"

def _normalize_gate_name(value):
    if isinstance(value, str):
        name = value.strip().upper().replace(" ", "_")
        return name or "UNKNOWN"

    matrix_name = _matrix_gate_name(value)
    if matrix_name is not None:
        return matrix_name

    return "UNKNOWN"

def _parse_operation(operation):
    """
    Return (gate_name, qubit_indices).

    Supported operation formats include:
        ("H", 0)
        ("CNOT", 0, 1)
        ("CNOT", (0, 1))
        {"gate": "H", "target": 0}
        {"name": "CNOT", "qubits": [0, 1]}

    Objects with gate/name and target/qubits attributes are also supported.
    """
    gate_value = None
    qubits = None

    if isinstance(operation, dict):
        for key in _GATE_NAME_KEYS:
            if key in operation:
                gate_value = operation[key]
                break

        for key in _QUBIT_KEYS:
            if key in operation:
                qubits = operation[key]
                break

        controls = operation.get("controls")
        if controls is not None:
            control_indices = _validate_qubit_indices(controls)
            target_indices = _validate_qubit_indices(qubits)

            if target_indices is None:
                qubits = control_indices
            else:
                qubits = control_indices + target_indices

    elif isinstance(operation, (tuple, list)):
        if len(operation) == 0:
            raise ValueError("Operations cannot be empty")

        gate_value = operation[0]

        if len(operation) == 2:
            qubits = operation[1]
        elif len(operation) > 2:
            qubits = operation[1:]

    else:
        for key in _GATE_NAME_KEYS:
            if hasattr(operation, key):
                gate_value = getattr(operation, key)
                break

        for key in _QUBIT_KEYS:
            if hasattr(operation, key):
                qubits = getattr(operation, key)
                break

        controls = getattr(operation, "controls", None)
        if controls is not None:
            control_indices = _validate_qubit_indices(controls)
            target_indices = _validate_qubit_indices(qubits)

            if target_indices is None:
                qubits = control_indices
            else:
                qubits = control_indices + target_indices

    gate_name = _normalize_gate_name(gate_value)
    qubit_indices = _validate_qubit_indices(qubits)

    return gate_name, qubit_indices

def _infer_qubit_count(operations, parsed_operations):
    highest_index = -1

    for _, qubits in parsed_operations:
        if qubits is not None:
            highest_index = max(highest_index, max(qubits))

    return highest_index + 1 if highest_index >= 0 else None

def count_gates(circuit_or_operations):
    """
    Count operations grouped by gate name.

    Measurement operations are included in the returned counts.
    """
    operations = _get_operations(circuit_or_operations)
    counts = {}

    for operation in operations:
        gate_name, _ = _parse_operation(operation)
        counts[gate_name] = counts.get(gate_name, 0) + 1

    return counts

def estimate_circuit_depth(circuit_or_operations):
    """
    Estimate quantum gate depth using a greedy earliest-available schedule.

    Operations acting on disjoint qubits may occupy the same layer.
    Operations without identifiable targets are conservatively
    treated as globally sequential.

    Measurement operations are excluded from gate depth.
    """
    operations = _get_operations(circuit_or_operations)

    last_layer = {}
    global_layer = 0
    depth = 0

    for operation in operations:
        gate_name, qubits = _parse_operation(operation)

        # Measurements are reported separately, not counted as gate layers.
        if gate_name in _MEASUREMENT_NAMES:
            continue

        if qubits is None:
            layer = max(depth, global_layer) + 1
            global_layer = layer
            depth = layer
            last_layer["__global__"] = layer
            continue

        if "__global__" in last_layer:
            earliest = last_layer["__global__"] + 1
        else:
            earliest = 1

        layer = max(
            [earliest]
            + [last_layer.get(qubit, 0) + 1 for qubit in qubits]
        )

        for qubit in qubits:
            last_layer[qubit] = layer

        depth = max(depth, layer)

    return depth
def estimate_statevector_memory_bytes(
    number_of_qubits,
    bytes_per_amplitude=16,
    copies=1,
):
    """
    Estimate memory required for statevector storage.

    Complex128 amplitudes normally require 16 bytes each.

    Formula:
        memory = copies * 2**number_of_qubits * bytes_per_amplitude
    """
    number_of_qubits = _validate_positive_integer(
        number_of_qubits,
        "number_of_qubits",
    )
    bytes_per_amplitude = _validate_positive_integer(
        bytes_per_amplitude,
        "bytes_per_amplitude",
    )
    copies = _validate_positive_integer(copies, "copies")

    return copies * (2 ** number_of_qubits) * bytes_per_amplitude

def estimate_measurement_resources(
    number_of_observables,
    shots_per_observable,
    repetitions=1,
):
    """
    Estimate measurement shots for independent observables.

    Assumes each observable is measured using the specified number
    of shots and repetitions.

    This does not account for grouping commuting observables.
    """
    number_of_observables = _validate_positive_integer(
        number_of_observables,
        "number_of_observables",
    )
    shots_per_observable = _validate_positive_integer(
        shots_per_observable,
        "shots_per_observable",
    )
    repetitions = _validate_positive_integer(
        repetitions,
        "repetitions",
    )

    total_shots = (
        number_of_observables
        * shots_per_observable
        * repetitions
    )

    return {
        "number_of_observables": number_of_observables,
        "shots_per_observable": shots_per_observable,
        "repetitions": repetitions,
        "total_shots": total_shots,
    }

def estimate_circuit_resources(
    circuit,
    number_of_qubits=None,
    shots_per_measurement=0,
    measurement_count=None,
    bytes_per_amplitude=16,
    statevector_copies=1,
):
    """
    Produce a resource report for a quantum circuit.

    The circuit must expose an operations collection, or be an
    iterable of supported operations.

    If number_of_qubits is not supplied, it is read from the circuit
    or inferred from operation targets.

    If measurement_count is omitted, measurement operations are
    counted by their recognized names.
    """
    operations = _get_operations(circuit)
    parsed = [_parse_operation(operation) for operation in operations]

    circuit_qubits = _get_circuit_qubit_count(
        circuit,
        number_of_qubits,
    )

    inferred_qubits = _infer_qubit_count(operations, parsed)

    if circuit_qubits is None:
        circuit_qubits = inferred_qubits

    if circuit_qubits is None:
        raise ValueError(
            "Cannot determine qubit count; provide number_of_qubits"
        )

    if inferred_qubits is not None and inferred_qubits > circuit_qubits:
        raise ValueError(
            "An operation targets a qubit outside the declared circuit"
        )

    shots_per_measurement = _validate_nonnegative_integer(
        shots_per_measurement,
        "shots_per_measurement",
    )

    gate_counts = {}
    detected_measurements = 0

    for gate_name, _ in parsed:
        gate_counts[gate_name] = gate_counts.get(gate_name, 0) + 1

        if gate_name in _MEASUREMENT_NAMES:
            detected_measurements += 1

    if measurement_count is None:
        measurement_count = detected_measurements
    else:
        measurement_count = _validate_nonnegative_integer(
            measurement_count,
            "measurement_count",
        )

    total_shots = measurement_count * shots_per_measurement

    memory_bytes = estimate_statevector_memory_bytes(
        circuit_qubits,
        bytes_per_amplitude,
        statevector_copies,
    )

    return {
        "number_of_qubits": circuit_qubits,
        "total_operations": len(operations),
        "gate_counts": gate_counts,
        "gate_count": sum(
            count
            for name, count in gate_counts.items()
            if name not in _MEASUREMENT_NAMES
        ),
        "measurement_count": measurement_count,
        "circuit_depth": estimate_circuit_depth(operations),
        "statevector_amplitudes": 2 ** circuit_qubits,
        "statevector_memory_bytes": memory_bytes,
        "statevector_memory_mib": memory_bytes / (1024 ** 2),
        "shots_per_measurement": shots_per_measurement,
        "estimated_total_shots": total_shots,
    }

def estimate_qubit_scaling(
    qubit_counts,
    bytes_per_amplitude=16,
    statevector_copies=1,
):
    """
    Calculate statevector memory scaling for several qubit counts.
    """
    try:
        counts = list(qubit_counts)
    except TypeError as exc:
        raise ValueError("qubit_counts must be an iterable") from exc

    if not counts:
        raise ValueError("qubit_counts cannot be empty")

    results = []

    for count in counts:
        count = _validate_positive_integer(count, "qubit count")
        memory = estimate_statevector_memory_bytes(
            count,
            bytes_per_amplitude,
            statevector_copies,
        )

        results.append({
            "number_of_qubits": count,
            "statevector_amplitudes": 2 ** count,
            "memory_bytes": memory,
            "memory_mib": memory / (1024 ** 2),
            "memory_gib": memory / (1024 ** 3),
        })

    return results

def compare_circuit_resources(
    circuits,
    shots_per_measurement=0,
):
    """
    Compare named circuits.

    circuits must be a mapping of descriptive names to circuit objects.
    """
    if not hasattr(circuits, "items"):
        raise ValueError("circuits must be a mapping of names to circuits")

    if not circuits:
        raise ValueError("At least one circuit is required")

    reports = {}

    for name, circuit in circuits.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Circuit names must be nonempty strings")

        reports[name] = estimate_circuit_resources(
            circuit,
            shots_per_measurement=shots_per_measurement,
        )

    return reports

def format_resource_report(report):
    """Format a circuit resource report as readable plain text."""
    required = {
        "number_of_qubits",
        "total_operations",
        "gate_counts",
        "gate_count",
        "measurement_count",
        "circuit_depth",
        "statevector_memory_bytes",
        "statevector_memory_mib",
        "estimated_total_shots",
    }

    if not isinstance(report, dict) or not required.issubset(report):
        raise ValueError("Invalid resource report")

    lines = [
        "Quantum Circuit Resource Report",
        "================================",
        f"Qubits: {report['number_of_qubits']}",
        f"Total operations: {report['total_operations']}",
        f"Gate operations: {report['gate_count']}",
        f"Measurements: {report['measurement_count']}",
        f"Circuit depth: {report['circuit_depth']}",
        "",
        "Gate counts:",
    ]

    for gate_name, count in sorted(report["gate_counts"].items()):
        lines.append(f"  {gate_name}: {count}")

    lines.extend([
        "",
        "Statevector memory estimate:",
        f"  {report['statevector_memory_bytes']} bytes",
        f"  {report['statevector_memory_mib']:.6f} MiB",
        "",
        f"Estimated measurement shots: {report['estimated_total_shots']}",
    ])

    return "\n".join(lines)