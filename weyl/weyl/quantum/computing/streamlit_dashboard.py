"""Streamlit interface for Weyl's quantum-computing package.

This module deliberately calls the existing Weyl APIs. It does not contain
an independent quantum simulator or substitute placeholder algorithms.
"""

from __future__ import annotations

import json
import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import html

from weyl.quantum.computing.circuits import QuantumCircuit
from weyl.quantum.computing.gates import (
    HADAMARD,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    PHASE_S,
)
from weyl.quantum.computing.multi_qubit_gates import CNOT, CONTROLLED_Z, SWAP
from weyl.quantum.computing.simulator_backend import SimulatorBackend
from weyl.quantum.computing.quantum_walk_search import run_quantum_walk_search
from weyl.quantum.computing.quantum_counting import run_quantum_counting
from weyl.quantum.computing.state_preparation import sample_prepared_state
from weyl.quantum.computing.quantum_arithmetic import simulate_quantum_arithmetic
from weyl.quantum.computing.hamiltonian_simulation import (
    simulate_hamiltonian_evolution_steps,
)
from weyl.quantum.computing.circuit_benchmarking import (
    benchmark_circuit,
    profile_circuit,
)


_SINGLE_QUBIT_GATES = {
    "H": HADAMARD,
    "X": PAULI_X,
    "Y": PAULI_Y,
    "Z": PAULI_Z,
    "S": PHASE_S,
}
_TWO_QUBIT_GATES = {
    "CNOT": CNOT,
    "CZ": CONTROLLED_Z,
    "SWAP": SWAP,
}
def _display_table(rows: list[dict[str, Any]], **kwargs: Any) -> None:
    """Display tabular results without relying on PyArrow."""
    if not rows:
        st.info("No results to display.")
        return

    columns = list(rows[0].keys())

    header = "".join(
        f"<th>{html.escape(str(column))}</th>"
        for column in columns
    )

    body = ""
    for row in rows:
        cells = "".join(
            f"<td>{html.escape(str(row.get(column, '')))}</td>"
            for column in columns
        )
        body += f"<tr>{cells}</tr>"

    table_html = f"""
    <div style="overflow-x:auto;">
      <table style="
          width:100%;
          border-collapse:collapse;
          font-size:14px;
          color:inherit;
      ">
        <thead>
          <tr>{header}</tr>
        </thead>
        <tbody>{body}</tbody>
      </table>
    </div>
    """

    st.markdown(table_html, unsafe_allow_html=True)

def _format_complex(value: complex) -> str:
    value = complex(value)
    return f"{value.real:+.5f}{value.imag:+.5f}j"


def _state_rows(state: np.ndarray) -> list[dict[str, Any]]:
    number_of_qubits = int(round(math.log2(len(state))))
    rows = []
    for index, amplitude in enumerate(state):
        rows.append(
            {
                "Basis state": format(index, f"0{number_of_qubits}b"),
                "Amplitude": _format_complex(amplitude),
                "Probability": float(abs(amplitude) ** 2),
            }
        )
    return rows


def _probability_chart(
    probabilities: np.ndarray,
    title: str,
    x_label: str = "Computational basis state",
    max_bars: int = 32,
) -> None:
    values = np.asarray(probabilities, dtype=float)
    indices = np.arange(values.size)
    if values.size > max_bars:
        indices = np.argsort(values)[-max_bars:]
        indices = indices[np.argsort(indices)]
    labels = [str(int(i)) for i in indices]

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(labels, values[indices])
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Probability")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _state_csv(state: np.ndarray) -> str:
    number_of_qubits = int(round(math.log2(len(state))))
    lines = ["basis_state,real_amplitude,imaginary_amplitude,probability"]
    for index, amplitude in enumerate(state):
        lines.append(
            f"{format(index, f'0{number_of_qubits}b')},"
            f"{amplitude.real:.12g},{amplitude.imag:.12g},"
            f"{abs(amplitude) ** 2:.12g}"
        )
    return "\n".join(lines)


def _counts_csv(counts: dict[Any, int], label: str = "outcome") -> str:
    lines = [f"{label},count"]
    for outcome, count in sorted(counts.items(), key=lambda item: str(item[0])):
        lines.append(f"{outcome},{count}")
    return "\n".join(lines)


def _make_circuit(number_of_qubits: int, operations: list[dict[str, Any]]) -> QuantumCircuit:
    circuit = QuantumCircuit(number_of_qubits)
    for operation in operations:
        gate_name = operation["gate"]
        targets = operation["targets"]
        if gate_name in _SINGLE_QUBIT_GATES:
            circuit.add_single_qubit_gate(_SINGLE_QUBIT_GATES[gate_name], targets[0])
        elif gate_name in _TWO_QUBIT_GATES:
            circuit.add_two_qubit_gate(_TWO_QUBIT_GATES[gate_name], tuple(targets))
        else:
            raise ValueError(f"Unsupported gate in circuit builder: {gate_name}")
    return circuit


def _circuit_operation_rows(operations: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    for index, operation in enumerate(operations, start=1):
        targets = ", ".join(f"q{q}" for q in operation["targets"])
        rows.append({"#": str(index), "Gate": operation["gate"], "Qubits": targets})
    return rows


def _render_circuit_studio() -> None:
    st.subheader("Quantum Circuit Studio")
    st.caption(
        "Compose a gate sequence, execute it with Weyl's SimulatorBackend, "
        "and inspect the resulting statevector and sampled measurements."
    )

    number_of_qubits = st.slider(
        "Number of qubits", min_value=1, max_value=8, value=2, step=1,
        key="weyl_circuit_qubit_count",
    )
    if st.session_state.get("weyl_ops_qubit_count") != number_of_qubits:
        st.session_state["weyl_ops_qubit_count"] = number_of_qubits
        st.session_state["weyl_circuit_operations"] = []
        st.session_state.pop("weyl_circuit_state_result", None)
        st.session_state.pop("weyl_circuit_counts_result", None)

    if "weyl_circuit_operations" not in st.session_state:
        st.session_state["weyl_circuit_operations"] = []

    st.markdown("**Quick templates**")
    template_columns = st.columns(2)
    with template_columns[0]:
        if st.button("Load Bell-state circuit", use_container_width=True):
            if number_of_qubits < 2:
                st.warning("A Bell-state circuit requires at least two qubits.")
            else:
                st.session_state["weyl_circuit_operations"] = [
                    {"gate": "H", "targets": [0]},
                    {"gate": "CNOT", "targets": [0, 1]},
                ]
                st.session_state.pop("weyl_circuit_state_result", None)
                st.session_state.pop("weyl_circuit_counts_result", None)
                st.rerun()
    with template_columns[1]:
        if st.button("Load GHZ-state circuit", use_container_width=True):
            if number_of_qubits < 2:
                st.warning("A GHZ-state circuit requires at least two qubits.")
            else:
                operations = [{"gate": "H", "targets": [0]}]
                operations.extend(
                    {"gate": "CNOT", "targets": [0, target]}
                    for target in range(1, number_of_qubits)
                )
                st.session_state["weyl_circuit_operations"] = operations
                st.session_state.pop("weyl_circuit_state_result", None)
                st.session_state.pop("weyl_circuit_counts_result", None)
                st.rerun()

    st.markdown("**Add a gate**")
    with st.form("weyl_add_gate_form", clear_on_submit=False):
        gate_name = st.selectbox(
            "Gate", options=["H", "X", "Y", "Z", "S", "CNOT", "CZ", "SWAP"]
        )
        first_target = st.selectbox(
            "First / target qubit", options=list(range(number_of_qubits)),
            format_func=lambda q: f"Qubit {q}",
        )
        second_target = st.selectbox(
            "Second qubit (for two-qubit gates)",
            options=list(range(number_of_qubits)),
            index=1 if number_of_qubits > 1 else 0,
            format_func=lambda q: f"Qubit {q}",
            disabled=number_of_qubits < 2,
        )
        add_gate = st.form_submit_button("Add gate", use_container_width=True)

    if add_gate:
        if gate_name in _TWO_QUBIT_GATES and number_of_qubits < 2:
            st.error("This gate requires two distinct qubits.")
        elif gate_name in _TWO_QUBIT_GATES and first_target == second_target:
            st.error("A two-qubit gate must act on two different qubits.")
        else:
            targets = [first_target]
            if gate_name in _TWO_QUBIT_GATES:
                targets.append(second_target)
            st.session_state["weyl_circuit_operations"].append(
                {"gate": gate_name, "targets": targets}
            )
            st.session_state.pop("weyl_circuit_state_result", None)
            st.session_state.pop("weyl_circuit_counts_result", None)
            st.rerun()

    operations = st.session_state["weyl_circuit_operations"]
    if operations:
        st.markdown("**Circuit operations**")
        _display_table(
            _circuit_operation_rows(operations),
            hide_index=True,
            use_container_width=True,
        )
        action_cols = st.columns([1, 1, 3])
        with action_cols[0]:
            if st.button("Remove last", use_container_width=True):
                operations.pop()
                st.session_state.pop("weyl_circuit_state_result", None)
                st.session_state.pop("weyl_circuit_counts_result", None)
                st.rerun()
        with action_cols[1]:
            if st.button("Clear circuit", use_container_width=True):
                st.session_state["weyl_circuit_operations"] = []
                st.session_state.pop("weyl_circuit_state_result", None)
                st.session_state.pop("weyl_circuit_counts_result", None)
                st.rerun()
    else:
        st.info("Your circuit is empty. Add gates or load a Bell/GHZ template.")

    shots_col, seed_col = st.columns(2)
    with shots_col:
        shots = st.number_input("Measurement shots", min_value=1, max_value=100_000, value=1000, step=100)
    with seed_col:
        seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1)

    run_col, _ = st.columns([1, 3])
    with run_col:
        execute = st.button(
            "Run circuit",
            type="primary",
            use_container_width=True,
            disabled=not operations,
        )

    if execute:
        try:
            circuit = _make_circuit(number_of_qubits, operations)
            backend = SimulatorBackend(max_qubits=number_of_qubits)
            state_result = backend.run(circuit)
            counts_result = backend.run(circuit, shots=int(shots), seed=int(seed))
            st.session_state["weyl_circuit_state_result"] = state_result
            st.session_state["weyl_circuit_counts_result"] = counts_result
            st.session_state["weyl_circuit_profile"] = profile_circuit(circuit)
            st.success("Circuit executed successfully on the Weyl statevector simulator.")
        except Exception as exc:  # Show actionable errors without crashing the app.
            st.error(f"Circuit execution failed: {exc}")

    state_result = st.session_state.get("weyl_circuit_state_result")
    counts_result = st.session_state.get("weyl_circuit_counts_result")
    if state_result is not None and counts_result is not None:
        statevector = state_result.statevector
        counts = counts_result.counts
        profile = st.session_state.get("weyl_circuit_profile", {})

        st.divider()
        st.markdown("**Execution results**")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Qubits", profile.get("number_of_qubits", number_of_qubits))
        metric_cols[1].metric("Gates", profile.get("total_gates", len(operations)))
        metric_cols[2].metric("Circuit depth", profile.get("circuit_depth", "—"))
        metric_cols[3].metric("Execution", f"{state_result.metadata.get('execution_time_seconds', 0):.4g} s")

        probabilities = np.abs(statevector) ** 2
        _probability_chart(probabilities, "Final state probabilities")

        result_columns = st.columns(2)
        with result_columns[0]:
            st.markdown("**Statevector**")
            _display_table(_state_rows(statevector), hide_index=True, use_container_width=True)
            st.download_button(
                "Download statevector CSV",
                data=_state_csv(statevector),
                file_name="weyl_statevector.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with result_columns[1]:
            st.markdown("**Measurement counts**")
            number_of_qubits_result = int(round(math.log2(len(statevector))))
            count_rows = [
                {
                    "Bitstring": format(int(bitstring, 2), f"0{number_of_qubits_result}b"),
                    "Count": count,
                }
                for bitstring, count in sorted(counts.items())
            ]
            _display_table(count_rows, hide_index=True, use_container_width=True)
            st.download_button(
                "Download counts CSV",
                data=_counts_csv(counts, "bitstring"),
                file_name="weyl_measurement_counts.csv",
                mime="text/csv",
                use_container_width=True,
            )


def _graph_for_walk(graph_type: str, number_of_vertices: int) -> list[list[int]]:
    if graph_type == "Cycle":
        return [sorted({(vertex - 1) % number_of_vertices, (vertex + 1) % number_of_vertices})
                for vertex in range(number_of_vertices)]
    if graph_type == "Path":
        graph = []
        for vertex in range(number_of_vertices):
            neighbors = []
            if vertex > 0:
                neighbors.append(vertex - 1)
            if vertex < number_of_vertices - 1:
                neighbors.append(vertex + 1)
            graph.append(neighbors)
        return graph
    return [
        [other for other in range(number_of_vertices) if other != vertex]
        for vertex in range(number_of_vertices)
    ]


def _render_quantum_walk() -> None:
    st.markdown("#### 1. Quantum Walk Search")
    st.caption("Discrete-time coined quantum walk search on a simple undirected graph.")
    c1, c2, c3 = st.columns(3)
    with c1:
        graph_type = st.selectbox("Graph topology", ["Cycle", "Path", "Complete"])
    with c2:
        vertices = st.slider("Vertices", min_value=3, max_value=10, value=6)
    with c3:
        iterations = st.slider("Walk iterations", min_value=0, max_value=30, value=5)

    marked = st.multiselect(
        "Marked target vertices",
        options=list(range(vertices)),
        default=[0],
        format_func=lambda vertex: f"Vertex {vertex}",
    )
    shots = st.number_input("Measurement shots", min_value=1, max_value=100_000, value=2000, step=500, key="walk_shots")
    seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1, key="walk_seed")

    if st.button("Run quantum walk search", type="primary", disabled=not marked):
        try:
            graph = _graph_for_walk(graph_type, vertices)
            st.session_state["weyl_walk_result"] = run_quantum_walk_search(
                graph=graph,
                marked_vertices=marked,
                iterations=iterations,
                shots=int(shots),
                seed=int(seed),
            )
        except Exception as exc:
            st.error(f"Quantum walk search failed: {exc}")

    result = st.session_state.get("weyl_walk_result")
    if result:
        m1, m2, m3 = st.columns(3)
        m1.metric("Marked-vertex probability", f"{result['marked_probability']:.4f}")
        m2.metric("Initial marked probability", f"{result['initial_marked_probability']:.4f}")
        m3.metric("State norm", f"{result['norm']:.10f}")
        _probability_chart(result["vertex_probabilities"], "Final vertex probability", "Vertex")
        st.markdown("**Sampled vertex counts**")
        count_values = [result["counts"].get(vertex, 0) for vertex in range(result["number_of_vertices"])]
        st.bar_chart({"Counts": count_values})
        st.download_button(
            "Download vertex counts CSV",
            data=_counts_csv(result["counts"], "vertex"),
            file_name="weyl_quantum_walk_counts.csv",
            mime="text/csv",
        )


def _render_quantum_counting() -> None:
    st.markdown("#### 2. Quantum Counting")
    st.caption("Estimate how many computational-basis states are marked using phase estimation.")
    c1, c2 = st.columns(2)
    with c1:
        search_qubits = st.slider("Search-register qubits", 1, 4, 2, key="count_search_qubits")
    with c2:
        counting_qubits = st.slider("Counting-register qubits", 1, 5, 4, key="count_counting_qubits")

    search_size = 2 ** search_qubits
    marked_states = st.multiselect(
        "Marked basis-state indices",
        options=list(range(search_size)),
        default=[0],
        format_func=lambda index: f"{index}  ({format(index, f'0{search_qubits}b')})",
        key="count_marked_states",
    )
    shots = st.number_input("Measurement shots", min_value=1, max_value=100_000, value=2000, step=500, key="count_shots")
    seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1, key="count_seed")

    if st.button("Run quantum counting", type="primary", disabled=not marked_states):
        try:
            st.session_state["weyl_counting_result"] = run_quantum_counting(
                number_of_search_qubits=search_qubits,
                marked_states=marked_states,
                number_of_counting_qubits=counting_qubits,
                shots=int(shots),
                seed=int(seed),
            )
        except Exception as exc:
            st.error(f"Quantum counting failed: {exc}")

    result = st.session_state.get("weyl_counting_result")
    if result:
        cols = st.columns(4)
        cols[0].metric("Actual marked states", result["number_of_marked_states"])
        cols[1].metric("Expected estimate", f"{result['estimated_marked_states']:.3f}")
        cols[2].metric("Most-likely estimate", f"{result['most_likely_estimate']:.3f}")
        cols[3].metric("Most-likely phase", f"{result['most_likely_phase']:.4f}")
        _probability_chart(result["probabilities"], "Counting-register phase probabilities", "Counting-register index")
        stats = {
            "Sample mean estimate": result["sample_mean"],
            "Sample standard deviation": result["sample_std"],
            "Sample median estimate": result["sample_median"],
            "Phase resolution": result["phase_resolution"],
        }
        _display_table(
            [{"Metric": key, "Value": value} for key, value in stats.items()],
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "Download counting outcomes CSV",
            data=_counts_csv(result["measurement_counts"], "phase_integer"),
            file_name="weyl_quantum_counting_counts.csv",
            mime="text/csv",
        )


def _target_state_from_controls(state_choice: str, custom_text: str) -> np.ndarray:
    sqrt2 = np.sqrt(2.0)
    if state_choice == "|0⟩":
        return np.array([1, 0], dtype=complex)
    if state_choice == "|1⟩":
        return np.array([0, 1], dtype=complex)
    if state_choice == "|+⟩":
        return np.array([1, 1], dtype=complex) / sqrt2
    if state_choice == "|−⟩":
        return np.array([1, -1], dtype=complex) / sqrt2
    if state_choice == "Bell state (2 qubits)":
        return np.array([1, 0, 0, 1], dtype=complex) / sqrt2
    if state_choice == "GHZ state (3 qubits)":
        return np.array([1, 0, 0, 0, 0, 0, 0, 1], dtype=complex) / sqrt2

    pairs = json.loads(custom_text)
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Custom amplitudes must be a non-empty JSON list of [real, imaginary] pairs.")
    amplitudes = []
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Each custom amplitude must be [real, imaginary].")
        amplitudes.append(complex(float(pair[0]), float(pair[1])))
    return np.asarray(amplitudes, dtype=complex)


def _render_state_preparation() -> None:
    st.markdown("#### 3. Quantum State Preparation")
    st.caption("Construct a preparation unitary and verify that it maps |00…0⟩ to the requested state.")
    choice = st.selectbox(
        "Target state",
        ["|0⟩", "|1⟩", "|+⟩", "|−⟩", "Bell state (2 qubits)", "GHZ state (3 qubits)", "Custom amplitudes"],
    )
    custom_text = ""
    if choice == "Custom amplitudes":
        st.caption("Enter JSON as a list of [real, imaginary] pairs. Example: [[0.70710678,0],[0,0.70710678]]")
        custom_text = st.text_area(
            "Complex amplitude pairs",
            value="[[0.70710678, 0], [0, 0.70710678]]",
            height=90,
        )
    shots = st.number_input("Measurement shots", min_value=1, max_value=100_000, value=2000, step=500, key="prep_shots")
    seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1, key="prep_seed")

    if st.button("Prepare and measure target state", type="primary"):
        try:
            target = _target_state_from_controls(choice, custom_text)
            st.session_state["weyl_preparation_result"] = sample_prepared_state(
                target, shots=int(shots), seed=int(seed)
            )
            st.session_state["weyl_preparation_error"] = None
        except Exception as exc:
            st.session_state["weyl_preparation_error"] = str(exc)

    error = st.session_state.get("weyl_preparation_error")
    if error:
        st.error(f"State preparation failed: {error}")
    result = st.session_state.get("weyl_preparation_result")
    if result:
        c1, c2, c3 = st.columns(3)
        c1.metric("Qubits", result["number_of_qubits"])
        c2.metric("Preparation fidelity", f"{result['fidelity']:.12f}")
        c3.metric("Shots", result["shots"])
        _probability_chart(result["probabilities"], "Prepared-state measurement probabilities")
        st.markdown("**Prepared statevector**")
        _display_table(_state_rows(result["prepared_state"]), hide_index=True, use_container_width=True)
        st.download_button(
            "Download prepared statevector CSV",
            data=_state_csv(result["prepared_state"]),
            file_name="weyl_prepared_state.csv",
            mime="text/csv",
        )


def _render_quantum_arithmetic() -> None:
    st.markdown("#### 4. Quantum Arithmetic")
    st.caption("Run reversible modular arithmetic as a full-register Weyl quantum circuit.")
    operation_label = st.selectbox(
        "Arithmetic operation",
        ["Addition: (a + b) mod 2ⁿ", "Subtraction: (b − a) mod 2ⁿ", "Constant addition: (b + c) mod 2ⁿ"],
    )
    operation = {
        "Addition: (a + b) mod 2ⁿ": "add",
        "Subtraction: (b − a) mod 2ⁿ": "subtract",
        "Constant addition: (b + c) mod 2ⁿ": "constant_add",
    }[operation_label]
    qubits_per_register = st.slider("Qubits per register", 1, 4, 2, key="arith_n")
    controlled = st.checkbox("Use an additional control qubit", value=False)
    constant = 1
    if operation == "constant_add":
        constant = st.number_input(
            "Constant c", min_value=-32, max_value=32, value=1, step=1
        )
    payload_qubits = 2 * qubits_per_register if operation in ("add", "subtract") else qubits_per_register
    total_qubits = payload_qubits + int(controlled)
    dimension = 2 ** total_qubits
    input_index = st.number_input(
        "Input computational-basis index",
        min_value=0,
        max_value=dimension - 1,
        value=0,
        step=1,
    )
    st.caption(
        f"Register layout: {'|control⟩|' if controlled else ''}"
        f"{'|a⟩|b⟩' if operation in ('add', 'subtract') else '|b⟩'}; "
        f"{total_qubits} total qubits; basis input "
        f"|{format(int(input_index), f'0{total_qubits}b')}⟩."
    )

    if st.button("Run quantum arithmetic", type="primary"):
        try:
            initial_state = np.zeros(dimension, dtype=complex)
            initial_state[int(input_index)] = 1.0
            st.session_state["weyl_arithmetic_result"] = simulate_quantum_arithmetic(
                number_of_qubits=qubits_per_register,
                operation=operation,
                initial_state=initial_state,
                constant=int(constant),
                controlled=controlled,
            )
        except Exception as exc:
            st.error(f"Quantum arithmetic failed: {exc}")

    result = st.session_state.get("weyl_arithmetic_result")
    if result:
        probabilities = np.abs(result["state"]) ** 2
        output_index = int(np.argmax(probabilities))
        cols = st.columns(3)
        cols[0].metric("Input basis index", int(input_index))
        cols[1].metric("Most likely output", output_index)
        cols[2].metric("Output probability", f"{probabilities[output_index]:.8f}")
        st.caption(
            "The implementation uses the register ordering documented by Weyl: "
            "|a⟩|b⟩ for addition/subtraction and |b⟩ for constant addition; "
            "the control register, when enabled, is the most significant qubit."
        )
        _probability_chart(probabilities, "Arithmetic output distribution", "Output basis index", max_bars=32)
        _display_table(_state_rows(result["state"]), hide_index=True, use_container_width=True)
        st.download_button(
            "Download arithmetic output CSV",
            data=_state_csv(result["state"]),
            file_name="weyl_quantum_arithmetic_output.csv",
            mime="text/csv",
        )


def _render_algorithm_lab() -> None:
    st.subheader("Quantum Algorithm Laboratory")
    choice = st.radio(
        "Algorithm",
        ["Quantum Walk Search", "Quantum Counting", "State Preparation", "Quantum Arithmetic"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if choice == "Quantum Walk Search":
        _render_quantum_walk()
    elif choice == "Quantum Counting":
        _render_quantum_counting()
    elif choice == "State Preparation":
        _render_state_preparation()
    else:
        _render_quantum_arithmetic()


def _render_hamiltonian_lab() -> None:
    st.subheader("Hamiltonian Simulation")
    st.caption(
        "Time evolution for a time-independent Hermitian one-qubit Hamiltonian, "
        "using Weyl's eigendecomposition implementation and natural units ℏ = 1."
    )
    col1, col2 = st.columns(2)
    with col1:
        omega_x = st.slider("X coupling coefficient", -3.0, 3.0, 1.0, 0.1)
        omega_z = st.slider("Z coupling coefficient", -3.0, 3.0, 0.5, 0.1)
    with col2:
        maximum_time = st.slider("Maximum evolution time", 0.1, 20.0, 6.0, 0.1)
        number_of_steps = st.slider("Time samples", 10, 300, 100, 10)
    initial_choice = st.selectbox("Initial state", ["|0⟩", "|1⟩", "|+⟩", "|−⟩"])
    initial_states = {
        "|0⟩": np.array([1, 0], dtype=complex),
        "|1⟩": np.array([0, 1], dtype=complex),
        "|+⟩": np.array([1, 1], dtype=complex) / np.sqrt(2),
        "|−⟩": np.array([1, -1], dtype=complex) / np.sqrt(2),
    }
    hamiltonian = 0.5 * omega_x * PAULI_X + 0.5 * omega_z * PAULI_Z
    st.markdown("**Hamiltonian used**")
    st.code(np.array2string(hamiltonian, precision=3), language="text")

    if st.button("Simulate time evolution", type="primary"):
        try:
            times = np.linspace(0.0, maximum_time, number_of_steps)
            result = simulate_hamiltonian_evolution_steps(
                hamiltonian,
                initial_states[initial_choice],
                times,
            )
            st.session_state["weyl_hamiltonian_result"] = result
        except Exception as exc:
            st.error(f"Hamiltonian simulation failed: {exc}")

    result = st.session_state.get("weyl_hamiltonian_result")
    if result:
        states = result["states"]
        populations = np.abs(states) ** 2
        fig, ax = plt.subplots(figsize=(9, 3.8))
        ax.plot(result["times"], populations[:, 0], label="P(|0⟩)")
        ax.plot(result["times"], populations[:, 1], label="P(|1⟩)")
        ax.set_xlabel("Time")
        ax.set_ylabel("Population")
        ax.set_ylim(0, 1)
        ax.set_title("Quantum-state population versus time")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        energy_fig, energy_ax = plt.subplots(figsize=(9, 3.2))
        energy_ax.plot(result["times"], result["energy_expectations"], label="Energy expectation")
        energy_ax.set_xlabel("Time")
        energy_ax.set_ylabel("⟨H⟩")
        energy_ax.set_title("Energy expectation (constant for this time-independent Hamiltonian)")
        energy_ax.grid(alpha=0.25)
        energy_ax.legend()
        energy_fig.tight_layout()
        st.pyplot(energy_fig, use_container_width=True)
        plt.close(energy_fig)

        final_state = states[-1]
        final_variance = float(result["energy_variances"][-1])
        a, b = st.columns(2)
        a.metric("Final energy expectation", f"{result['energy_expectations'][-1]:.8f}")
        b.metric("Final energy variance", f"{final_variance:.8g}")
        st.markdown("**Final statevector**")
        _display_table(_state_rows(final_state), hide_index=True, use_container_width=True)
        st.download_button(
            "Download evolution data CSV",
            data=(
                "time,p0,p1,energy_expectation,energy_variance\n" + "\n".join(
                    f"{t:.12g},{p[0]:.12g},{p[1]:.12g},{e:.12g},{v:.12g}"
                    for t, p, e, v in zip(
                        result["times"], populations,
                        result["energy_expectations"], result["energy_variances"],
                    )
                )
            ),
            file_name="weyl_hamiltonian_evolution.csv",
            mime="text/csv",
        )


def _make_benchmark_circuit(number_of_qubits: int, layers: int, pattern: str) -> QuantumCircuit:
    circuit = QuantumCircuit(number_of_qubits)
    for _ in range(layers):
        if pattern in ("Hadamard layers", "Alternating entangling layers"):
            for qubit in range(number_of_qubits):
                circuit.add_single_qubit_gate(HADAMARD, qubit)
        if pattern == "Pauli-X layers":
            for qubit in range(number_of_qubits):
                circuit.add_single_qubit_gate(PAULI_X, qubit)
        if pattern in ("Nearest-neighbor CNOT chain", "Alternating entangling layers"):
            for qubit in range(number_of_qubits - 1):
                circuit.add_two_qubit_gate(CNOT, (qubit, qubit + 1))
    return circuit


def _render_benchmark_backend() -> None:
    st.subheader("Circuit Benchmarking")
    st.caption("Profile circuit structure and benchmark repeated statevector simulation.")
    c1, c2, c3 = st.columns(3)
    with c1:
        qubits = st.slider("Benchmark qubits", 1, 9, 4, key="bench_qubits")
    with c2:
        layers = st.slider("Circuit layers", 1, 20, 4, key="bench_layers")
    with c3:
        pattern = st.selectbox(
            "Circuit pattern",
            ["Hadamard layers", "Pauli-X layers", "Nearest-neighbor CNOT chain", "Alternating entangling layers"],
        )
    repetitions = st.slider("Timing repetitions", 1, 20, 5)
    warmup = st.slider("Warm-up runs", 0, 5, 1)

    if st.button("Run circuit benchmark", type="primary"):
        try:
            circuit = _make_benchmark_circuit(qubits, layers, pattern)
            profile = profile_circuit(circuit)
            benchmark = benchmark_circuit(
                circuit,
                repetitions=int(repetitions),
                warmup=int(warmup),
            )
            st.session_state["weyl_benchmark_result"] = {
                "profile": profile,
                "benchmark": benchmark,
            }
        except Exception as exc:
            st.error(f"Benchmark failed: {exc}")

    result = st.session_state.get("weyl_benchmark_result")
    if result:
        profile = result["profile"]
        benchmark = result["benchmark"]
        metrics = st.columns(4)
        metrics[0].metric("Total gates", profile["total_gates"])
        metrics[1].metric("Circuit depth", profile["circuit_depth"])
        metrics[2].metric("Mean runtime", f"{benchmark['mean_execution_time_seconds']:.6g} s")
        metrics[3].metric("Median runtime", f"{benchmark['median_execution_time_seconds']:.6g} s")
        rows = [
            {"Measurement": "Single-qubit gates", "Value": profile["single_qubit_gates"]},
            {"Measurement": "Two-qubit gates", "Value": profile["two_qubit_gates"]},
            {"Measurement": "Multi-qubit gates", "Value": profile["multi_qubit_gates"]},
            {"Measurement": "Statevector memory estimate (MiB)", "Value": profile["statevector_memory_mebibytes"]},
            {"Measurement": "Dense full-register operator estimate (GiB)", "Value": profile["dense_operator_memory_gibibytes"]},
            {"Measurement": "Minimum execution time (s)", "Value": benchmark["minimum_execution_time_seconds"]},
            {"Measurement": "Maximum execution time (s)", "Value": benchmark["maximum_execution_time_seconds"]},
            {"Measurement": "Runtime standard deviation (s)", "Value": benchmark["standard_deviation_seconds"]},
            {"Measurement": "Python-traced peak memory (bytes)", "Value": benchmark["python_traced_peak_bytes"]},
        ]
        _display_table(rows, hide_index=True, use_container_width=True)
        st.caption(
            "Memory tracing reports Python-tracked allocations and may exclude native NumPy allocations. "
            "Benchmark timings depend on the computer and current system load."
        )
        times = benchmark["execution_times_seconds"]
        st.bar_chart({"Execution time (s)": times})

    st.divider()
    st.subheader("Quantum Backend Interface")
    backend = SimulatorBackend(max_qubits=12)
    capabilities = backend.capabilities
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Active backend**")
        st.code(backend.name)
        st.write("Execution engine: Weyl local statevector simulator")
        st.write("Backend type: Simulator")
    with col_b:
        st.markdown("**Reported capabilities**")
        st.write(f"Supported operations: {', '.join(capabilities.supported_operation_types)}")
        st.write(f"Maximum qubits: {capabilities.max_qubits}")
        st.write(f"Statevector mode: {'Yes' if capabilities.supports_statevector else 'No'}")
        st.write(f"Shot-based mode: {'Yes' if capabilities.supports_shots else 'No'}")

    st.info(
        "The backend abstraction is in place, but this installation currently provides only the local "
        "simulator. No physical quantum hardware provider, account authentication, or cloud job submission "
        "is configured."
    )
    if st.button("Run backend Bell-state validation"):
        try:
            bell = QuantumCircuit(2)
            bell.add_single_qubit_gate(HADAMARD, 0)
            bell.add_two_qubit_gate(CNOT, (0, 1))
            state_result = backend.run(bell)
            counts_result = backend.run(bell, shots=1000, seed=42)
            st.session_state["weyl_backend_demo"] = {
                "state": state_result.statevector,
                "counts": counts_result.counts,
                "metadata": state_result.metadata,
            }
        except Exception as exc:
            st.error(f"Backend validation failed: {exc}")

    demo = st.session_state.get("weyl_backend_demo")
    if demo:
        st.success("Backend execution completed.")
        _display_table(_state_rows(demo["state"]), hide_index=True, use_container_width=True)
        st.write("Sampled counts", demo["counts"])
        st.write("Execution metadata", demo["metadata"])


def render_quantum_dashboard() -> None:
    """Render Weyl's quantum-computing workspace inside the main Streamlit app."""
    st.markdown(
        """
        <style>
        .weyl-q-header { padding: 0.35rem 0 0.75rem 0; }
        .weyl-q-kicker { color: #79c0ff; font-size: 0.78rem; letter-spacing: .14em; font-weight: 700; }
        .weyl-q-subtitle { color: #a7b5c9; margin-top: -0.45rem; }
        </style>
        <div class="weyl-q-header">
          <div class="weyl-q-kicker">WEYL COMPUTATION · QUANTUM LAB</div>
          <h1>Quantum Computing</h1>
          <div class="weyl-q-subtitle">Build circuits, run algorithms, and inspect numerical results.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "Circuit Studio",
            "Quantum Algorithms",
            "Hamiltonian Simulation",
            "Benchmark & Backend",
        ]
    )
    with tabs[0]:
        _render_circuit_studio()
    with tabs[1]:
        _render_algorithm_lab()
    with tabs[2]:
        _render_hamiltonian_lab()
    with tabs[3]:
        _render_benchmark_backend()

    st.divider()
    st.caption(
        "Weyl Computation · Quantum Computing Lab. Results are produced by the project's "
        "existing NumPy-based quantum algorithms and local simulator."
    )
