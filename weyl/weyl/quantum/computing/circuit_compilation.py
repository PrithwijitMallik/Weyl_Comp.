
"""Compile supported quantum circuits into a configurable native gate set."""

import numpy as np

from .gates import (
    IDENTITY,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    HADAMARD,
    PHASE_S,
)
from .multi_qubit_gates import CNOT, CONTROLLED_Z, SWAP
from .circuits import QuantumCircuit
from .circuit_optimization import circuits_equivalent


T_GATE = np.array(
    [
        [1.0, 0.0],
        [0.0, np.exp(1j * np.pi / 4)],
    ],
    dtype=complex,
)

T_DAG_GATE = T_GATE.conj().T
S_DAG_GATE = PHASE_S.conj().T

GATE_MATRICES = {
    "I": IDENTITY,
    "X": PAULI_X,
    "Y": PAULI_Y,
    "Z": PAULI_Z,
    "H": HADAMARD,
    "S": PHASE_S,
    "S_DAG": S_DAG_GATE,
    "T": T_GATE,
    "T_DAG": T_DAG_GATE,
    "CNOT": CNOT,
    "CZ": CONTROLLED_Z,
    "SWAP": SWAP,
}

SINGLE_QUBIT_GATES = {
    name: matrix
    for name, matrix in GATE_MATRICES.items()
    if matrix.shape == (2, 2)
}

TWO_QUBIT_GATES = {
    name: matrix
    for name, matrix in GATE_MATRICES.items()
    if matrix.shape == (4, 4)
}

DEFAULT_NATIVE_GATES = frozenset({"H", "S", "T", "CNOT"})

SUPPORTED_NATIVE_GATES = frozenset(GATE_MATRICES)


def _validate_native_gates(native_gates):
    """Validate and normalize a requested native gate set."""
    if isinstance(native_gates, str):
        raise TypeError("native_gates must be an iterable of gate names.")

    try:
        gates = frozenset(native_gates)
    except TypeError as exc:
        raise TypeError("native_gates must be an iterable of gate names.") from exc

    if not gates:
        raise ValueError("native_gates cannot be empty.")

    if not all(isinstance(gate, str) for gate in gates):
        raise TypeError("Every native gate name must be a string.")

    unknown = gates - SUPPORTED_NATIVE_GATES
    if unknown:
        raise ValueError(f"Unsupported native gates: {sorted(unknown)}")

    return gates


def _validate_circuit(circuit):
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a QuantumCircuit instance.")

    if (
        not isinstance(circuit.number_of_qubits, int)
        or circuit.number_of_qubits < 1
    ):
        raise ValueError("Circuit must contain at least one qubit.")

    if not isinstance(circuit.operations, list):
        raise TypeError("circuit.operations must be a list.")


def identify_compiler_gate(matrix, tolerance=1e-10):
    """Identify a supported gate matrix by numerical comparison."""
    matrix = np.asarray(matrix, dtype=complex)

    if matrix.shape == (2, 2):
        candidates = SINGLE_QUBIT_GATES
    elif matrix.shape == (4, 4):
        candidates = TWO_QUBIT_GATES
    else:
        return None

    for name, candidate in candidates.items():
        if np.allclose(matrix, candidate, atol=tolerance, rtol=0):
            return name

    return None


def _single_qubit_decomposition(name):
    """Return an exact supported decomposition for a one-qubit gate."""
    recipes = {
        "X": ["H", "Z", "H"],
        "Y": ["S", "X", "S_DAG"],
        "Z": ["S", "S"],
        "S_DAG": ["S", "S", "S"],
        "S": ["T", "T"],
    }
    return recipes.get(name)


def _resolve_single_gate(name, native_gates, stack=()):
    """Recursively resolve a gate into native one-qubit gates."""
    if name in native_gates:
        return [name]

    if name == "I":
        return []

    if name in stack:
        raise ValueError(f"Circular decomposition detected for gate {name}.")

    recipe = _single_qubit_decomposition(name)
    if recipe is None:
        raise ValueError(
            f"Cannot compile gate {name}: it is not native and "
            "no supported decomposition is available."
        )

    resolved = []
    for child in recipe:
        resolved.extend(
            _resolve_single_gate(child, native_gates, stack + (name,))
        )

    return resolved



def _resolve_two_qubit_gate(name, native_gates):
    """Resolve supported two-qubit gates into native operations."""
    if name in native_gates:
        return [(name, None)]

    if name == "CZ":
        required = {"H", "CNOT"}
        if not required.issubset(native_gates):
            raise ValueError("CZ decomposition requires native H and CNOT gates.")
        return [
            ("H", "second"),
            ("CNOT", None),
            ("H", "second"),
        ]

    if name == "SWAP":
        if "CNOT" not in native_gates:
            raise ValueError("SWAP decomposition requires native CNOT gates.")
        return [
            ("CNOT", "forward"),
            ("CNOT", "reverse"),
            ("CNOT", "forward"),
        ]

    raise ValueError(
        f"Cannot compile gate {name}: it is not native and "
        "no supported decomposition is available."
    )

def _copy_operation(operation):
    """Copy a circuit operation without modifying the source circuit."""
    if not isinstance(operation, tuple) or len(operation) != 3:
        raise ValueError("Each circuit operation must be a three-item tuple.")

    kind, gate, targets = operation
    gate = np.asarray(gate, dtype=complex).copy()

    if kind == "single":
        if not isinstance(targets, (int, np.integer)):
            raise ValueError("A single-qubit operation needs an integer target.")
        return kind, gate, int(targets)

    if kind == "two":
        if (
            not isinstance(targets, (tuple, list))
            or len(targets) != 2
            or not all(isinstance(q, (int, np.integer)) for q in targets)
        ):
            raise ValueError("A two-qubit operation needs two integer targets.")
        return kind, gate, tuple(int(q) for q in targets)

    raise ValueError(f"Unsupported circuit operation type: {kind}")


def compile_circuit(
    circuit,
    native_gates=DEFAULT_NATIVE_GATES,
    tolerance=1e-10,
    verify=True,
):
    """
    Compile a circuit into a selected native gate set.

    Supported source gates:
      - One qubit: I, X, Y, Z, H, S, S†, T, T†
      - Two qubits: CNOT, CZ, SWAP

    The compiler does not approximate arbitrary rotation gates.
    """
    _validate_circuit(circuit)

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be a positive finite number.")

    if not isinstance(verify, bool):
        raise TypeError("verify must be a boolean.")

    native_gates = _validate_native_gates(native_gates)

    compiled = QuantumCircuit(circuit.number_of_qubits)

    for original_operation in circuit.operations:
        kind, gate, targets = _copy_operation(original_operation)

        if kind == "single":
            target = targets
            if not 0 <= target < circuit.number_of_qubits:
                raise ValueError("Single-qubit target is outside the circuit.")

            name = identify_compiler_gate(gate, tolerance)
            if name is None or name not in SINGLE_QUBIT_GATES:
                raise ValueError("Unsupported single-qubit gate matrix.")

            resolved = _resolve_single_gate(name, native_gates)

            for native_name in resolved:
                compiled.operations.append(
                    (
                        "single",
                        SINGLE_QUBIT_GATES[native_name].copy(),
                        target,
                    )
                )

        else:
            first, second = targets

            if first == second:
                raise ValueError("Two-qubit targets must be different.")

            if not (
                0 <= first < circuit.number_of_qubits
                and 0 <= second < circuit.number_of_qubits
            ):
                raise ValueError("Two-qubit target is outside the circuit.")

            name = identify_compiler_gate(gate, tolerance)
            if name not in TWO_QUBIT_GATES:
                raise ValueError("Unsupported two-qubit gate matrix.")

            resolved = _resolve_two_qubit_gate(name, native_gates)

            for native_name, placement in resolved:
                if placement == "second":
                    compiled.operations.append(
                        (
                            "single",
                            HADAMARD.copy(),
                            second,
                        )
                    )
                elif placement == "forward":
                    compiled.operations.append(
                        ("two", CNOT.copy(), (first, second))
                    )
                elif placement == "reverse":
                    compiled.operations.append(
                        ("two", CNOT.copy(), (second, first))
                    )
                elif native_name in SINGLE_QUBIT_GATES:
                    raise ValueError(
                        "Unexpected single-qubit operation in two-qubit recipe."
                    )
                else:
                    compiled.operations.append(
                        (
                            "two",
                            TWO_QUBIT_GATES[native_name].copy(),
                            (first, second),
                        )
                    )

    if verify and not circuits_equivalent(
        circuit,
        compiled,
        tolerance=max(tolerance, 1e-9),
        trials=10,
        seed=42,
    ):
        raise RuntimeError(
            "Compilation verification failed: compiled circuit is not equivalent."
        )

    return compiled


def validate_compiled_circuit(
    circuit,
    native_gates=DEFAULT_NATIVE_GATES,
    tolerance=1e-10,
):
    """Return whether every operation in a circuit belongs to the native set."""
    _validate_circuit(circuit)
    native_gates = _validate_native_gates(native_gates)

    for operation in circuit.operations:
        kind, gate, _ = _copy_operation(operation)
        name = identify_compiler_gate(gate, tolerance)

        if name is None or name not in native_gates:
            return False

        if kind == "single" and name not in SINGLE_QUBIT_GATES:
            return False

        if kind == "two" and name not in TWO_QUBIT_GATES:
            return False

    return True


def compare_compilation_resources(original, compiled):
    """Compare operation counts before and after compilation."""
    _validate_circuit(original)
    _validate_circuit(compiled)

    if original.number_of_qubits != compiled.number_of_qubits:
        raise ValueError("Circuits must have the same number of qubits.")

    before = len(original.operations)
    after = len(compiled.operations)

    reduction = (
        100.0 * (before - after) / before
        if before
        else 0.0
    )

    return {
        "operations_before": before,
        "operations_after": after,
        "operation_change": after - before,
        "operation_reduction_percent": reduction,
    }
