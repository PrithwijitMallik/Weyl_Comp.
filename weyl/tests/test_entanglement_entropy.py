
import numpy as np
import pytest

from weyl.quantum.entanglement_entropy import (
    von_neumann_entropy,
    reduced_state_entropy,
    bipartite_entanglement_entropy,
    reduced_state_purity,
    linear_entropy,
    is_entangled_pure_state,
)


def bell_state_density_matrix():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    return np.outer(state, state.conj())


def product_state_density_matrix():
    state = np.array([0, 1, 0, 0], dtype=complex)
    return np.outer(state, state.conj())


def test_pure_state_entropy_is_zero():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert von_neumann_entropy(rho) == pytest.approx(0.0)


def test_maximally_mixed_qubit_entropy_is_one():
    rho = np.eye(2, dtype=complex) / 2
    assert von_neumann_entropy(rho) == pytest.approx(1.0)


def test_maximally_mixed_four_dimensional_entropy_is_two():
    rho = np.eye(4, dtype=complex) / 4
    assert von_neumann_entropy(rho) == pytest.approx(2.0)


def test_nonuniform_mixed_state_entropy():
    probabilities = np.array([0.75, 0.25])
    rho = np.diag(probabilities)
    expected = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    assert von_neumann_entropy(rho) == pytest.approx(expected)


def test_zero_eigenvalues_are_handled():
    rho = np.diag([1.0, 0.0, 0.0])
    assert von_neumann_entropy(rho) == pytest.approx(0.0)


def test_complex_density_matrix_entropy():
    state = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(state, state.conj())
    assert von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-10)


def test_bell_state_entanglement_entropy():
    rho = bell_state_density_matrix()
    assert bipartite_entanglement_entropy(rho, [2, 2]) == pytest.approx(1.0)


def test_bell_state_entropy_same_for_both_subsystems():
    rho = bell_state_density_matrix()

    entropy_a = bipartite_entanglement_entropy(rho, [2, 2], subsystem=0)
    entropy_b = bipartite_entanglement_entropy(rho, [2, 2], subsystem=1)

    assert entropy_a == pytest.approx(entropy_b)
    assert entropy_a == pytest.approx(1.0)


def test_product_state_entanglement_entropy_is_zero():
    rho = product_state_density_matrix()
    assert bipartite_entanglement_entropy(rho, [2, 2]) == pytest.approx(0.0)


def test_reduced_entropy_of_bell_state():
    rho = bell_state_density_matrix()
    assert reduced_state_entropy(rho, [2, 2], [0]) == pytest.approx(1.0)


def test_reduced_entropy_of_product_state():
    rho = product_state_density_matrix()
    assert reduced_state_entropy(rho, [2, 2], [0]) == pytest.approx(0.0)


def test_bell_state_reduced_purity_is_half():
    rho = bell_state_density_matrix()
    purity = reduced_state_purity(rho, [2, 2], [0])
    assert purity == pytest.approx(0.5)


def test_product_state_reduced_purity_is_one():
    rho = product_state_density_matrix()
    purity = reduced_state_purity(rho, [2, 2], [0])
    assert purity == pytest.approx(1.0)


def test_linear_entropy_of_pure_state_is_zero():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert linear_entropy(rho) == pytest.approx(0.0)


def test_linear_entropy_of_maximally_mixed_qubit():
    rho = np.eye(2, dtype=complex) / 2
    assert linear_entropy(rho) == pytest.approx(0.5)


def test_bell_state_is_entangled():
    rho = bell_state_density_matrix()
    assert is_entangled_pure_state(rho, [2, 2]) is True


def test_product_state_is_not_entangled():
    rho = product_state_density_matrix()
    assert is_entangled_pure_state(rho, [2, 2]) is False


def test_entropy_rejects_non_square_matrix():
    with pytest.raises(ValueError):
        von_neumann_entropy(np.array([[1, 0, 0], [0, 1, 0]]))


def test_entropy_rejects_non_hermitian_matrix():
    rho = np.array([[0.5, 1], [0, 0.5]], dtype=complex)
    with pytest.raises(ValueError):
        von_neumann_entropy(rho)


def test_entropy_rejects_negative_eigenvalue():
    rho = np.diag([1.2, -0.2])
    with pytest.raises(ValueError):
        von_neumann_entropy(rho)


def test_entropy_rejects_invalid_tolerance():
    rho = np.eye(2) / 2
    with pytest.raises(ValueError):
        von_neumann_entropy(rho, tolerance=0)


def test_bipartite_entropy_rejects_mixed_global_state():
    rho = np.eye(4, dtype=complex) / 4
    with pytest.raises(ValueError):
        bipartite_entanglement_entropy(rho, [2, 2])


def test_bipartite_entropy_rejects_wrong_subsystem_count():
    rho = bell_state_density_matrix()
    with pytest.raises(ValueError):
        bipartite_entanglement_entropy(rho, [2, 2, 2])


def test_bipartite_entropy_rejects_invalid_subsystem():
    rho = bell_state_density_matrix()
    with pytest.raises(ValueError):
        bipartite_entanglement_entropy(rho, [2, 2], subsystem=2)


def test_entanglement_check_rejects_mixed_global_state():
    rho = np.eye(4, dtype=complex) / 4
    with pytest.raises(ValueError):
        is_entangled_pure_state(rho, [2, 2])


def test_reduced_entropy_supports_multiple_retained_subsystems():
    state = np.zeros(8, dtype=complex)
    state[0] = 1.0
    rho = np.outer(state, state.conj())

    result = reduced_state_entropy(rho, [2, 2, 2], [0, 2])
    assert result == pytest.approx(0.0)


def test_entropy_is_nonnegative():
    rho = np.diag([0.6, 0.3, 0.1])
    assert von_neumann_entropy(rho) >= 0.0


def test_entropy_does_not_exceed_log_dimension():
    rho = np.diag([0.6, 0.3, 0.1])
    assert von_neumann_entropy(rho) <= np.log2(3)


def test_bell_state_entropy_is_one_bit_for_complex_phase_variant():
    state = np.array([1, 0, 0, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(state, state.conj())

    assert bipartite_entanglement_entropy(rho, [2, 2]) == pytest.approx(1.0)
