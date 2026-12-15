
import gc
import platform
import statistics
import time
import tracemalloc

import numpy as np

from .simulator import simulate_circuit
from .analysis import estimate_statevector_memory


def _validate_circuit(circuit):
    if not hasattr(circuit, "number_of_qubits"):
        raise ValueError("A valid QuantumCircuit is required.")

    if not hasattr(circuit, "operations"):
        raise ValueError("Circuit operations are missing.")

    number_of_qubits = circuit.number_of_qubits

    if (
        not isinstance(number_of_qubits, int)
        or isinstance(number_of_qubits, bool)
        or number_of_qubits < 1
    ):
        raise ValueError("Circuit must have a positive qubit count.")

    for operation in circuit.operations:
        if not isinstance(operation, tuple) or len(operation) != 3:
            raise ValueError("Circuit contains an invalid operation.")

        operation_type, gate, targets = operation

        if operation_type == "single":
            target_qubits = (targets,)
        elif operation_type in ("two", "multi"):
            target_qubits = targets
        else:
            raise ValueError("Unknown circuit operation.")

        if not isinstance(target_qubits, (tuple, list)):
            raise ValueError("Invalid operation targets.")

        if len(target_qubits) < 1:
            raise ValueError("An operation must target at least one qubit.")

        if len(set(target_qubits)) != len(target_qubits):
            raise ValueError("Operation targets must be distinct.")

        for qubit in target_qubits:
            if (
                not isinstance(qubit, int)
                or isinstance(qubit, bool)
                or not 0 <= qubit < number_of_qubits
            ):
                raise ValueError("Operation contains an invalid qubit.")

        dimension = 2 ** len(target_qubits)
        matrix = np.asarray(gate, dtype=complex)

        if matrix.shape != (dimension, dimension):
            raise ValueError("Operation gate has an invalid dimension.")

        if not np.all(np.isfinite(matrix)):
            raise ValueError("Operation gate contains non-finite values.")

        if not np.allclose(
            matrix.conj().T @ matrix,
            np.eye(dimension),
            atol=1e-10,
            rtol=0.0,
        ):
            raise ValueError("Operation gate must be unitary.")


def profile_circuit(circuit):
    """
    Calculate circuit statistics, including multi-qubit gates
    and parallel circuit depth.
    """
    _validate_circuit(circuit)

    number_of_qubits = circuit.number_of_qubits

    gate_counts = {
        "single": 0,
        "two": 0,
        "multi": 0,
    }

    qubit_layers = [0] * number_of_qubits

    for operation_type, gate, targets in circuit.operations:
        gate_counts[operation_type] += 1

        target_qubits = (
            (targets,)
            if operation_type == "single"
            else tuple(targets)
        )

        layer = max(
            qubit_layers[qubit]
            for qubit in target_qubits
        ) + 1

        for qubit in target_qubits:
            qubit_layers[qubit] = layer

    memory = estimate_statevector_memory(number_of_qubits)

    dense_operator_bytes = (
        16 * (4 ** number_of_qubits)
    )

    return {
        "number_of_qubits": number_of_qubits,
        "total_gates": len(circuit.operations),
        "single_qubit_gates": gate_counts["single"],
        "two_qubit_gates": gate_counts["two"],
        "multi_qubit_gates": gate_counts["multi"],
        "circuit_depth": max(qubit_layers, default=0),
        "statevector_memory_bytes": memory["bytes"],
        "statevector_memory_mebibytes": memory["mebibytes"],
        "dense_operator_memory_bytes": dense_operator_bytes,
        "dense_operator_memory_gibibytes": (
            dense_operator_bytes / (1024 ** 3)
        ),
    }


def benchmark_circuit(
    circuit,
    initial_state=None,
    repetitions=10,
    warmup=2,
    seed=None,
):
    """
    Benchmark circuit simulation.

    Timing uses time.perf_counter().
    Python-tracked memory uses tracemalloc and does not
    represent all NumPy native allocations.
    """
    _validate_circuit(circuit)

    for name, value in (
        ("repetitions", repetitions),
        ("warmup", warmup),
    ):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < (1 if name == "repetitions" else 0)
        ):
            raise ValueError(f"{name} has an invalid value.")

    if seed is not None and (
        not isinstance(seed, int)
        or isinstance(seed, bool)
    ):
        raise ValueError("seed must be an integer or None.")

    dimension = 2 ** circuit.number_of_qubits

    if initial_state is None:
        state = None
    else:
        state = np.asarray(initial_state, dtype=complex)

        if state.shape != (dimension,):
            raise ValueError("Initial state dimension is incorrect.")

        if not np.all(np.isfinite(state)):
            raise ValueError("Initial state must be finite.")

        if not np.isclose(np.linalg.norm(state), 1.0):
            raise ValueError("Initial state must be normalized.")

        state = state.copy()

    for _ in range(warmup):
        simulate_circuit(circuit, state)

    gc.collect()

    execution_times = []

    for _ in range(repetitions):
        start = time.perf_counter()

        simulate_circuit(circuit, state)

        elapsed = time.perf_counter() - start
        execution_times.append(elapsed)

    gc.collect()

    memory_tracing_was_active = tracemalloc.is_tracing()

    if not memory_tracing_was_active:
        tracemalloc.start()

    tracemalloc.reset_peak()

    simulate_circuit(circuit, state)

    current_memory, peak_memory = tracemalloc.get_traced_memory()

    if not memory_tracing_was_active:
        tracemalloc.stop()

    result = profile_circuit(circuit)

    result.update({
        "execution_times_seconds": execution_times,
        "mean_execution_time_seconds": statistics.mean(
            execution_times
        ),
        "median_execution_time_seconds": statistics.median(
            execution_times
        ),
        "minimum_execution_time_seconds": min(execution_times),
        "maximum_execution_time_seconds": max(execution_times),
        "standard_deviation_seconds": (
            statistics.stdev(execution_times)
            if len(execution_times) > 1
            else 0.0
        ),
        "python_traced_current_bytes": current_memory,
        "python_traced_peak_bytes": peak_memory,
        "memory_measurement": (
            "Python-tracked allocations; excludes some native allocations"
        ),
        "repetitions": repetitions,
        "warmup": warmup,
        "seed": seed,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
    })

    return result


def benchmark_circuits(
    circuits,
    repetitions=10,
    warmup=2,
):
    """
    Benchmark multiple circuits independently.
    """
    if not isinstance(circuits, (list, tuple)) or not circuits:
        raise ValueError("circuits must be a non-empty list or tuple.")

    results = []

    for index, circuit in enumerate(circuits):
        result = benchmark_circuit(
            circuit,
            repetitions=repetitions,
            warmup=warmup,
        )

        result["circuit_index"] = index
        results.append(result)

    return results


def benchmark_qubit_scaling(
    circuit_factory,
    qubit_counts,
    repetitions=5,
    warmup=1,
):
    """
    Benchmark circuits generated for different qubit counts.

    circuit_factory must be a callable accepting one integer:
    the requested number of qubits.
    """
    if not callable(circuit_factory):
        raise ValueError("circuit_factory must be callable.")

    if not isinstance(qubit_counts, (list, tuple)) or not qubit_counts:
        raise ValueError("qubit_counts must be a non-empty sequence.")

    if len(set(qubit_counts)) != len(qubit_counts):
        raise ValueError("Qubit counts must be unique.")

    results = []

    for number_of_qubits in qubit_counts:
        if (
            not isinstance(number_of_qubits, int)
            or isinstance(number_of_qubits, bool)
            or number_of_qubits < 1
        ):
            raise ValueError("Qubit counts must be positive integers.")

        circuit = circuit_factory(number_of_qubits)

        if circuit.number_of_qubits != number_of_qubits:
            raise ValueError(
                "Factory returned a circuit with the wrong qubit count."
            )

        result = benchmark_circuit(
            circuit,
            repetitions=repetitions,
            warmup=warmup,
        )

        results.append(result)

    return results


def create_benchmark_report(results):
    """
    Create a compact, structured benchmark report.
    """
    if not isinstance(results, (list, tuple)) or not results:
        raise ValueError("results must be a non-empty sequence.")

    required_fields = (
        "number_of_qubits",
        "total_gates",
        "circuit_depth",
        "median_execution_time_seconds",
        "statevector_memory_bytes",
    )

    report = []

    for result in results:
        if not isinstance(result, dict):
            raise ValueError("Each result must be a dictionary.")

        for field in required_fields:
            if field not in result:
                raise ValueError(
                    f"Benchmark result is missing {field}."
                )

        report.append({
            field: result[field]
            for field in required_fields
        })

    return {
        "benchmark_count": len(report),
        "benchmarks": report,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
    }
