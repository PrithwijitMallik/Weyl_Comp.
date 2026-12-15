# WEYL — Open-Source Computational Physics Laboratory

**Weyl** is an open-source, Python-first computational physics laboratory designed to make numerical simulation, quantum mechanics, and quantum computing accessible through scientific software.

The project combines numerical methods, physical models, quantum algorithms, and interactive visualization in one extensible environment.

## Project Modules

### 1. Classical Dynamics
- Ordinary differential equation solvers.
- Forward Euler and fourth-order Runge–Kutta (RK4) methods.
- Classical harmonic oscillator simulations.
- Energy conservation and numerical error diagnostics.

### 2. Heat Equation Solver
- Two-dimensional heat diffusion.
- Explicit FTCS numerical scheme.
- Gaussian and Fourier-mode initial conditions.
- Temperature-field visualization and CSV export.

### 3. Quantum Mechanics
Implemented foundations include:
- Quantum states and operators.
- Density matrices.
- General quantum measurements.
- Partial trace.
- Entanglement entropy.
- Quantum time evolution.
- Spin operators and entanglement utilities.

### 4. Quantum Computing
The quantum computing package includes:
- Quantum circuits, gates, and multi-qubit operations.
- Statevector simulation.
- Quantum walk search and quantum counting.
- Quantum state preparation and arithmetic.
- Hamiltonian simulation.
- Quantum Fourier transform and phase estimation.
- Variational and optimization algorithms.
- Quantum error correction and noise simulation.
- Circuit benchmarking and backend abstractions.

The interactive Quantum Computing dashboard currently organizes its core workflows into four tabs.

**Hardware status:** The current backend implementation provides a local Weyl statevector simulator and an extensible backend interface. Physical quantum hardware providers and cloud execution are not yet configured.

## Interactive Application

Weyl uses Streamlit to provide an accessible graphical interface for exploring computational physics.

Run the application from the project directory:

```powershell
python -m streamlit run app.py
```

Then open:

`http://localhost:8501`

## Installation

Clone the repository:

```powershell
git clone https://github.com/PrithwijitMallik/weyl.git
cd weyl/weyl
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Testing

Run the automated test suite:

```powershell
python -m pytest -v
```

## Project Structure

```text
weyl/
├── app.py
├── requirements.txt
├── tests/
├── weyl/
│   ├── dynamics/
│   ├── inference/
│   ├── quantum/
│   │   └── computing/
│   ├── research_record/
│   └── symbolic/
└── README.md
```

## Scientific Philosophy

Weyl emphasizes:
- Mathematical transparency.
- Reproducible numerical experiments.
- Explicit validation and testing.
- Modular and extensible scientific software.
- Accessible interactive tools for independent research.

## Development Status

Weyl is under active development. Implemented modules and their validation status should be assessed individually. Not every planned physical model or hardware integration is complete.

## License

See the [LICENSE](LICENSE) file.
