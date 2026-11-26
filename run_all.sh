#!/usr/bin/env bash

# Elastic Quantum Ring
# Computational reproducibility workflow

set -euo pipefail

cd "$(dirname "$0")"

mkdir -p results/tables
mkdir -p results/figures
mkdir -p results/logs

PYTHON="${PYTHON:-python}"

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export MPLBACKEND=Agg

run_experiment() {

    local id="$1"
    local script="$2"

    echo
    echo "================================================"
    echo "Experiment: $id"
    echo "Script: $script"
    echo "================================================"

    "$PYTHON" -u "$script" \
        2>&1 | tee "results/logs/${id}.log"

    echo "Completed: $id"
}

run_experiment E01 scripts/fig01_potencial_tan_inkson.py

run_experiment E02 scripts/fig02_densidade_radial.py

run_experiment E03 scripts/fig03_energia_confinamento_beta.py

run_experiment E04 scripts/fig05_dvis_geometry.py

run_experiment E05 scripts/E05_symbolic_audit.py

run_experiment E06 scripts/E06_polynomial_n1.py

run_experiment E07 scripts/E07_polynomial_n2.py

run_experiment E08 scripts/E08_spectral_solver.py

run_experiment E09 scripts/E09_exact_validation.py

run_experiment E10 scripts/E10_convergence.py

run_experiment E11 scripts/E11_fixed_hamiltonian_spectra.py

run_experiment E12 scripts/E12_radial_localization.py

run_experiment E13 scripts/E13_self_adjoint_extensions.py

run_experiment E13G scripts/E13G_critical_state_audit.py

run_experiment E14 scripts/E14_fixed_physical_potential.py

run_experiment E15 scripts/E15_angular_longitudinal.py

run_experiment E16 scripts/E16_euclidean_limit.py

echo
echo "================================================"
echo "All computational experiments completed."
echo "================================================"

