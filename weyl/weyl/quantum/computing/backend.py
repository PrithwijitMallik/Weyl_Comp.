
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BackendCapabilities:
    """Describe the execution capabilities of a quantum backend."""

    supported_operation_types: tuple = ("single", "two", "multi")
    max_qubits: int | None = None
    supports_statevector: bool = True
    supports_shots: bool = True
    is_simulator: bool = False


@dataclass
class BackendResult:
    """Standardized result returned by a quantum backend."""

    backend_name: str
    execution_mode: str
    statevector: np.ndarray | None = None
    counts: dict | None = None
    shots: int | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.execution_mode not in ("statevector", "shots"):
            raise ValueError("Invalid backend execution mode.")

        if self.execution_mode == "statevector":
            if self.statevector is None or self.counts is not None:
                raise ValueError(
                    "Statevector results require a statevector only."
                )

            self.statevector = np.asarray(
                self.statevector,
                dtype=complex
            ).copy()

            if not np.all(np.isfinite(self.statevector)):
                raise ValueError("Statevector must contain finite values.")

            if not np.isclose(np.linalg.norm(self.statevector), 1.0):
                raise ValueError("Statevector must be normalized.")

            if self.shots is not None:
                raise ValueError(
                    "Statevector execution cannot have a shot count."
                )

        else:
            if self.counts is None or self.statevector is not None:
                raise ValueError(
                    "Shot results require measurement counts only."
                )

            if (
                not isinstance(self.shots, int)
                or isinstance(self.shots, bool)
                or self.shots <= 0
            ):
                raise ValueError("Shot results require positive shots.")

            if not isinstance(self.counts, dict):
                raise ValueError("Measurement counts must be a dictionary.")

            if any(
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
                for count in self.counts.values()
            ):
                raise ValueError("Measurement counts must be non-negative integers.")

            if sum(self.counts.values()) != self.shots:
                raise ValueError("Measurement counts must sum to shots.")

            self.counts = self.counts.copy()

        self.metadata = dict(self.metadata)

    def as_dict(self):
        """Return a serializable-style dictionary of result fields."""

        return {
            "backend_name": self.backend_name,
            "execution_mode": self.execution_mode,
            "statevector": (
                self.statevector.copy()
                if self.statevector is not None
                else None
            ),
            "counts": (
                self.counts.copy()
                if self.counts is not None
                else None
            ),
            "shots": self.shots,
            "metadata": self.metadata.copy(),
        }


class QuantumBackend(ABC):
    """
    Abstract interface for quantum circuit execution backends.

    Concrete backends implement run() and provide a name and
    capability description.
    """

    @property
    @abstractmethod
    def name(self):
        """Return the backend identifier."""
        raise NotImplementedError

    @property
    @abstractmethod
    def capabilities(self):
        """Return a BackendCapabilities instance."""
        raise NotImplementedError

    def validate_circuit(self, circuit):
        """
        Check whether a circuit is structurally valid and supported
        by this backend.
        """

        if not hasattr(circuit, "number_of_qubits"):
            raise ValueError("A valid quantum circuit is required.")

        if not hasattr(circuit, "operations"):
            raise ValueError("Circuit operations are missing.")

        number_of_qubits = circuit.number_of_qubits

        if (
            not isinstance(number_of_qubits, int)
            or isinstance(number_of_qubits, bool)
            or number_of_qubits < 1
        ):
            raise ValueError("Circuit must have a positive qubit count.")

        capabilities = self.capabilities

        if (
            capabilities.max_qubits is not None
            and number_of_qubits > capabilities.max_qubits
        ):
            raise ValueError("Circuit exceeds backend qubit capacity.")

        for operation in circuit.operations:
            if not isinstance(operation, tuple) or len(operation) != 3:
                raise ValueError("Circuit contains an invalid operation.")

            operation_type, gate, targets = operation

            if operation_type not in capabilities.supported_operation_types:
                raise ValueError(
                    f"Backend does not support {operation_type} operations."
                )

            if operation_type == "single":
                target_qubits = (targets,)
            elif operation_type == "two":
                if not isinstance(targets, (tuple, list)) or len(targets) != 2:
                    raise ValueError("Two-qubit operations need two targets.")
                target_qubits = tuple(targets)
            elif operation_type == "multi":
                if not isinstance(targets, (tuple, list)) or len(targets) < 2:
                    raise ValueError("Multi-qubit operations need two or more targets.")
                target_qubits = tuple(targets)
            else:
                raise ValueError("Unknown circuit operation.")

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

            try:
                matrix = np.asarray(gate, dtype=complex)
            except (TypeError, ValueError) as error:
                raise ValueError("Invalid gate matrix.") from error

            if matrix.shape != (dimension, dimension):
                raise ValueError("Gate matrix has an invalid dimension.")

            if not np.all(np.isfinite(matrix)):
                raise ValueError("Gate matrix contains non-finite values.")

            if not np.allclose(
                matrix.conj().T @ matrix,
                np.eye(dimension),
                atol=1e-10,
                rtol=0.0,
            ):
                raise ValueError("Gate matrix must be unitary.")

        return True

    @abstractmethod
    def run(
        self,
        circuit,
        initial_state=None,
        shots=None,
        seed=None,
    ):
        """
        Execute a circuit.

        Concrete implementations return a BackendResult.
        """
        raise NotImplementedError
