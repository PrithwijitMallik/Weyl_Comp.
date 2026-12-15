from .gates import (
    IDENTITY,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    HADAMARD,
    PHASE_S,
    is_unitary,
    apply_gate,
)

from .multi_qubit_gates import (
    CNOT,
    CONTROLLED_Z,
    SWAP,
)

from .circuits import QuantumCircuit

from .simulator import (
    apply_single_qubit_gate,
    apply_two_qubit_gate,
    apply_multi_qubit_gate,
    simulate_circuit,
)
from .measurement import measure_circuit

from .analysis import (
    analyze_circuit,
    calculate_circuit_depth,
    estimate_statevector_memory,
)
from .teleportation import (
    prepare_teleportation_state,
    prepare_bell_pair,
    apply_alice_operations,
    measure_alice_qubits,
    apply_bob_corrections,
    teleport_state,
)
from .grover import (
    grover_oracle,
    grover_diffusion,
    grover_iteration,
    grover_search,
)
from .qft import (
    quantum_fourier_transform,
    build_qft_circuit,
    build_approximate_qft_circuit,
)
from .noise import (
    bit_flip_noise,
    phase_flip_noise,
    depolarizing_noise,
    apply_kraus_channel,
)
from .phase_estimation import (
    estimate_phase,
    controlled_unitary,
    controlled_unitary_powers,
    build_phase_estimation_circuit,
)
from .visualization import identify_gate, plot_quantum_circuit
from .quantum_walk import simulate_quantum_walk
from .quantum_error_correction import (
    encode_bit_flip,
    apply_bit_flip_error,
    detect_bit_flip_error,
    correct_bit_flip_error,
)
from .phase_flip_error_correction import (
    encode_phase_flip,
    apply_phase_flip_error,
    detect_phase_flip_error,
    correct_phase_flip_error,
)
from .shor_error_correction import (
    encode_shor_code,
    apply_shor_error,
    detect_shor_error,
    correct_shor_error,
)
from .tomography import (
    validate_density_matrix,
    create_density_matrix,
    pauli_expectation,
    simulate_pauli_measurements,
    calculate_measurement_statistics,
    reconstruct_density_matrix,
    reconstruct_from_measurements,
)
from .multi_qubit_tomography import (
    validate_multi_qubit_density_matrix,
    create_multi_qubit_density_matrix,
    multi_qubit_pauli_operator,
    multi_qubit_pauli_expectation,
    generate_measurement_settings,
    simulate_multi_qubit_measurements,
    calculate_multi_qubit_measurement_statistics,
    reconstruct_multi_qubit_density_matrix,
    reconstruct_multi_qubit_from_measurements,
)

from .process_tomography import (
    validate_kraus_channel,
    validate_quantum_channel,
    apply_quantum_channel,
    create_choi_matrix,
    validate_choi_matrix,
    kraus_to_chi,
    validate_chi_matrix,
    chi_to_choi,
    choi_to_chi,
    reconstruct_kraus_operators,
    reconstruct_process_from_choi,
    process_fidelity,
    average_gate_fidelity,
    prepare_process_input_states,
    reconstruct_choi_from_output_states,
    reconstruct_process_from_outputs,
    simulate_process_outputs,
    process_tomography,
    create_depolarizing_channel,
    create_bit_flip_channel,
    create_phase_flip_channel,
    create_identity_channel,
    create_unitary_channel,
    identify_dominant_pauli_process,
)
from .noise_mitigation import (
    is_physical_density_matrix,
    apply_pauli_noise,
    apply_bit_flip_noise,
    apply_phase_flip_noise,
    apply_depolarizing_noise,
    bloch_vector,
    density_matrix_from_bloch_vector,
    state_fidelity,
    state_purity,
    estimate_pauli_error_rates,
    pauli_channel_from_error_rates,
    scale_pauli_noise,
    mitigate_pauli_noise,
    zero_noise_extrapolation,
    zero_noise_extrapolation_analysis,
    compare_noise_fidelity,
)

from .resource_estimation import (
    count_gates,
    estimate_circuit_depth,
    estimate_statevector_memory_bytes,
    estimate_measurement_resources,
    estimate_circuit_resources,
    estimate_qubit_scaling,
    compare_circuit_resources,
    format_resource_report,
)
from .circuit_optimization import (
    optimize_circuit,
    circuits_equivalent,
    compare_circuit_optimization,
)

from .circuit_compilation import (
    T_GATE,
    T_DAG_GATE,
    DEFAULT_NATIVE_GATES,
    identify_compiler_gate,
    compile_circuit,
    validate_compiled_circuit,
    compare_compilation_resources,
)

from .circuit_scheduling import (
    schedule_circuit,
    flatten_schedule,
    validate_schedule,
    scheduled_circuit_depth,
    compare_scheduling_resources,
)

from .circuit_noise import (
    validate_density_matrix,
    state_to_density_matrix,
    create_noise_model,
    apply_local_kraus_channel,
    simulate_circuit_density_matrix,
    simulate_noisy_circuit,
    state_fidelity,
    density_matrix_purity,
    density_matrix_trace_distance,
    compare_ideal_and_noisy_circuits,
)
from .readout_noise import (
    create_readout_error_model,
    validate_readout_error_model,
    apply_readout_noise_to_bitstring,
    apply_readout_noise_to_counts,
    measure_circuit_with_readout_noise,
    calibrate_readout_error_model,
    build_readout_confusion_matrix,
    mitigate_readout_counts,
    readout_mitigation_report,
)

from .vqe import (
    hardware_efficient_ansatz,
    calculate_energy,
    vqe_energy,
    exact_ground_state_energy,
    run_vqe,
)

from .qaoa import (
    calculate_cut_value,
    exact_max_cut,
    prepare_initial_state,
    apply_cost_unitary,
    apply_mixer_unitary,
    qaoa_state,
    qaoa_energy,
    sample_qaoa,
    run_qaoa,
)

from .quantum_annealing import (
    calculate_cut_value,
    exact_max_cut,
    annealing_schedule,
    build_mixer_hamiltonian,
    build_problem_hamiltonian,
    build_annealing_hamiltonian,
    prepare_initial_state,
    simulate_quantum_annealing,
    sample_quantum_annealing,
    run_quantum_annealing,
)
from .amplitude_amplification import (
    build_phase_oracle,
    apply_phase_oracle,
    build_reflection_operator,
    apply_reflection,
    amplitude_amplification,
    sample_amplified_state,
    run_amplitude_amplification,
)
from .quantum_walk_search import (
    build_directed_edge_space,
    initialize_walk_state,
    apply_marked_vertex_oracle,
    apply_grover_coin,
    apply_flip_flop_shift,
    calculate_vertex_probabilities,
    simulate_quantum_walk_search,
    sample_vertex_measurements,
    run_quantum_walk_search,
)
from .quantum_counting import (
    build_counting_oracle,
    build_counting_diffusion,
    build_grover_operator,
    build_controlled_grover_power,
    build_quantum_counting_circuit,
    estimate_marked_states_from_phase,
    simulate_quantum_counting,
    sample_quantum_counting,
    run_quantum_counting,
)
from .state_preparation import (
    validate_target_state,
    prepare_single_qubit_state,
    build_state_preparation_unitary,
    build_state_preparation_circuit,
    simulate_state_preparation,
    sample_prepared_state,
)
from .quantum_arithmetic import (
    build_addition_unitary,
    build_subtraction_unitary,
    build_constant_addition_unitary,
    build_controlled_addition_unitary,
    build_controlled_subtraction_unitary,
    build_controlled_constant_addition_unitary,
    build_quantum_arithmetic_circuit,
    simulate_quantum_arithmetic,
)

from .hamiltonian_simulation import (
    validate_hamiltonian,
    build_time_evolution_operator,
    simulate_hamiltonian_evolution,
    simulate_hamiltonian_evolution_steps,
    calculate_energy_expectation,
    calculate_energy_variance,
)
from .circuit_benchmarking import (
    profile_circuit,
    benchmark_circuit,
    benchmark_circuits,
    benchmark_qubit_scaling,
    create_benchmark_report,
)
from .backend import (
    QuantumBackend,
    BackendCapabilities,
    BackendResult,
)

from .simulator_backend import SimulatorBackend
"""Quantum mechanics tools for Weyl Computation."""
