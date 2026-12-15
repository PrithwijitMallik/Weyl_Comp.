import numpy as np


def evolve_state(state, hamiltonian, time, hbar=1.0):
    """
    Evolve a quantum state under a time-independent
    Hermitian Hamiltonian.

    Uses spectral decomposition of the Hamiltonian.
    """

    state = np.asarray(state, dtype=complex)
    hamiltonian = np.asarray(hamiltonian, dtype=complex)

    if state.ndim != 1 or state.size == 0:
        raise ValueError("State must be a non-empty vector.")

    if hamiltonian.ndim != 2:
        raise ValueError("Hamiltonian must be a matrix.")

    if hamiltonian.shape[0] != hamiltonian.shape[1]:
        raise ValueError("Hamiltonian must be square.")

    if hamiltonian.shape[0] != state.size:
        raise ValueError("Hamiltonian and state dimensions must match.")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values.")

    if not np.all(np.isfinite(hamiltonian)):
        raise ValueError("Hamiltonian must contain finite values.")

    if not np.isfinite(time):
        raise ValueError("Time must be finite.")

    if not np.isfinite(hbar) or hbar <= 0:
        raise ValueError("hbar must be positive and finite.")

    if not np.allclose(hamiltonian, hamiltonian.conj().T):
        raise ValueError("Hamiltonian must be Hermitian.")

    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)

    coefficients = eigenvectors.conj().T @ state

    phase_factors = np.exp(-1j * eigenvalues * time / hbar)

    evolved_state = eigenvectors @ (phase_factors * coefficients)

    return evolved_state