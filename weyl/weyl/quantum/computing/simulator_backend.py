
import platform
import time

import numpy as np

from .backend import (
    BackendCapabilities,
    BackendResult,
    QuantumBackend,
)
from .simulator import simulate_circuit
from .measurement import measure_circuit


class SimulatorBackend(QuantumBackend):
    """Execute quantum circuits using Weyl's local statevector simulator."""

    def __init__(self, max_qubits=None):
        if max_qubits is not None and (
            not isinstance(max_qubits, int)
            or isinstance(max_qubits, bool)
            or max_qubits < 1
        ):
            raise ValueError("max_qubits must be a positive integer or None.")

        self.max_qubits = max_qubits

    @property
    def name(self):
        return "weyl-statevector"

    @property
    def capabilities(self):
        return BackendCapabilities(
            supported_operation_types=("single", "two", "multi"),
            max_qubits=self.max_qubits,
            supports_statevector=True,
            supports_shots=True,
            is_simulator=True,
        )

    def run(
        self,
        circuit,
        initial_state=None,
        shots=None,
        seed=None,
    ):
        """Execute a circuit and return a standardized BackendResult."""

        self.validate_circuit(circuit)

        if shots is not None:
            if (
                not isinstance(shots, int)
                or isinstance(shots, bool)
                or shots <= 0
            ):
                raise ValueError("shots must be a positive integer.")

            if not self.capabilities.supports_shots:
                raise ValueError("This backend does not support shot execution.")

        elif not self.capabilities.supports_statevector:
            raise ValueError("This backend does not support statevector execution.")

        if seed is not None and (
            not isinstance(seed, int)
            or isinstance(seed, bool)
        ):
            raise ValueError("seed must be an integer or None.")

        if initial_state is not None:
            state = np.asarray(initial_state, dtype=complex)

            dimension = 2 ** circuit.number_of_qubits

            if state.shape != (dimension,):
                raise ValueError("Initial state dimension is incorrect.")

            if not np.all(np.isfinite(state)):
                raise ValueError("Initial state must contain finite values.")

            if not np.isclose(np.linalg.norm(state), 1.0):
                raise ValueError("Initial state must be normalized.")

            initial_state = state.copy()

        start = time.perf_counter()

        if shots is None:
            statevector = simulate_circuit(
                circuit,
                initial_state=initial_state,
            )

            elapsed = time.perf_counter() - start

            return BackendResult(
                backend_name=self.name,
                execution_mode="statevector",
                statevector=statevector,
                metadata={
                    "number_of_qubits": circuit.number_of_qubits,
                    "number_of_operations": len(circuit.operations),
                    "execution_time_seconds": elapsed,
                    "python_version": platform.python_version(),
                    "numpy_version": np.__version__,
                },
            )

        counts = measure_circuit(
            circuit,
            shots=shots,
            initial_state=initial_state,
            seed=seed,
        )

        elapsed = time.perf_counter() - start

        return BackendResult(
            backend_name=self.name,
            execution_mode="shots",
            counts=counts,
            shots=shots,
            metadata={
                "number_of_qubits": circuit.number_of_qubits,
                "number_of_operations": len(circuit.operations),
                "execution_time_seconds": elapsed,
                "seed": seed,
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
            },
        )
