#!/usr/bin/env python3
"""
E13G - Independent critical zero-mode audit.

Compare the FEM eigensolver with the direct
rank-one critical-state construction.
"""

from pathlib import Path
import sys
import csv

import numpy as np

from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.spectral_solver import (
    assemble_matrices,
    count_nodes,
)

from src.robin_solver import (
    solve_boundary_spectrum,
    critical_robin_parameter,
)

TAB = ROOT/"results"/"tables"

TAB.mkdir(parents=True, exist_ok=True)

CASES = [

    ("C1", 0.25, 1.0, 0.0),
    ("C2", 4.0, 1.0, 0.0),
    ("C3", 9.0, 1.0, 0.0),
    ("C4", 4.0, 1.0, 4.0),

]

MESHES = [2400, 4800]

CHECKS = []
ROWS = []


def check(name, condition):

    passed = bool(condition)

    CHECKS.append(passed)

    print(
        f"{name:52s}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed


def mass_dual_residual(K, M, v, energy):

    # Residual in the dual mass norm.
    #
    # For M-normalized eigenvectors, this
    # has the same units as the eigenvalue.

    r = K @ v-energy*(M @ v)

    z = spsolve(M, r)

    return np.sqrt(
        max(float(r @ z), 0.0)
    )


print("="*90)
print("E13G - INDEPENDENT CRITICAL STATE AUDIT")
print("="*90)

for name, delta, q, G in CASES:

    for N in MESHES:

        X = 12.0

        print()
        print("-"*90)

        print(
            f"{name}: delta={delta:g}, "
            f"q={q:g}, G={G:g}, N={N}"
        )

        # Unperturbed Neumann matrices.

        u, K0, M, free = assemble_matrices(

            delta=delta,
            q=q,
            gamma_squared=G,

            n_elements=N,
            x_max=X,

            boundary="neumann",
            quadrature_order=8,

        )

        e0 = np.zeros(K0.shape[0])

        e0[0] = 1.0

        z = spsolve(K0, e0)

        lambda_direct = -1.0/z[0]

        v_direct = z/np.sqrt(
            z @ (M @ z)
        )

        # Independent evaluation of lambda_crit.

        lambda_solver = critical_robin_parameter(

            delta,
            q,
            G,

            n_elements=N,
            x_max=X,

        )

        # Matrix with critical Robin coupling.

        _, Kc, Mc, free_c = assemble_matrices(

            delta=delta,
            q=q,
            gamma_squared=G,

            n_elements=N,
            x_max=X,

            boundary="robin",
            robin_lambda=lambda_direct,

            quadrature_order=8,

        )

        # Numerical eigenstate.

        result, shift = solve_boundary_spectrum(

            delta=delta,
            q=q,
            gamma_squared=G,

            boundary="robin",

            robin_lambda=lambda_direct,

            n_states=5,
            n_elements=N,
            x_max=X,

            quadrature_order=8,
            tol=1e-11,

        )

        energy = result.energies[0]

        v_fem = result.wavefunctions[
            0, free_c
        ].copy()

        overlap = float(
            v_direct @ (M @ v_fem)
        )

        phase = (
            1.0 if overlap >= 0
            else -1.0
        )

        difference = (
            phase*v_fem-v_direct
        )

        weighted_error = np.sqrt(

            max(
                float(
                    difference
                    @ (M @ difference)
                ),
                0.0,
            )

        )

        fidelity = overlap**2

        direct_energy = float(
            v_direct @ (Kc @ v_direct)
        )

        direct_norm = float(
            v_direct @ (M @ v_direct)
        )

        fem_norm = float(
            v_fem @ (M @ v_fem)
        )

        dual_direct = mass_dual_residual(
            Kc, Mc, v_direct, 0.0
        )

        dual_fem = mass_dual_residual(
            Kc, Mc, v_fem, energy
        )

        # Use the first positive excitation as
        # a characteristic spectral energy scale.
        #
        # This remains nonzero at the critical
        # transition.

        energy_scale = max(
            1.0,
            abs(result.energies[1]),
        )

        scaled_dual_direct = (
            dual_direct/energy_scale
        )

        scaled_dual_fem = (
            dual_fem/energy_scale
        )

        print(
            f"lambda_critical: {lambda_direct:.12f}"
        )

        print(
            f"Numerical eigenvalue: {energy:.6e}"
        )

        print(
            f"Direct Rayleigh quotient: "
            f"{direct_energy:.6e}"
        )

        print(
            f"Fidelity: {fidelity:.15f}"
        )

        print(
            f"Weighted L2 distance: "
            f"{weighted_error:.6e}"
        )

        print(
            f"Direct scaled dual residual: "
            f"{scaled_dual_direct:.6e}"
        )

        print(
            f"FEM scaled dual residual: "
            f"{scaled_dual_fem:.6e}"
        )

        tests = {

            "Critical parameter agreement":

                abs(
                    lambda_direct-lambda_solver
                ) < 1e-10,

            "Direct weighted normalization":

                abs(direct_norm-1) < 1e-9,

            "Numerical weighted normalization":

                abs(fem_norm-1) < 1e-9,

            "Direct Rayleigh quotient near zero":

                abs(direct_energy) < 1e-7,

            "Numerical ground energy near zero":

                abs(energy) < 1e-7,

            "Critical-state fidelity":

                1-1e-9 <= fidelity <= 1+1e-9,

            "Weighted eigenfunction distance":

                weighted_error < 1e-5,

            "Direct scaled dual residual":

                scaled_dual_direct < 1e-5,

            "Numerical scaled dual residual":

                scaled_dual_fem < 1e-5,

            "Normwise matrix residual":

                np.max(result.residuals) < 1e-6,

            "Ground-state node count":

                count_nodes(result, 0) == 0,

            "Positive excited states":

                np.all(result.energies[1:] > 0),

        }

        for test, condition in tests.items():

            check(test, condition)

        ROWS.append({

            "case": name,

            "delta": delta,
            "q": q,
            "gamma_squared": G,

            "N": N,
            "x_max": X,

            "lambda_critical": lambda_direct,

            "epsilon_fem": energy,

            "epsilon_direct": direct_energy,

            "fidelity": fidelity,

            "weighted_l2_error":
                weighted_error,

            "direct_dual_residual":
                dual_direct,

            "fem_dual_residual":
                dual_fem,

            "direct_scaled_dual_residual":
                scaled_dual_direct,

            "fem_scaled_dual_residual":
                scaled_dual_fem,

            "normwise_residual":
                result.residuals[0],

            "spectral_shift": shift,

            "status":
                "PASS" if all(tests.values())
                else "FAIL",

        })


path = TAB/"E13G_critical_state_audit.csv"

with path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(ROWS[0]),
    )

    writer.writeheader()
    writer.writerows(ROWS)


print()
print("="*90)
print("E13G SUMMARY")
print("="*90)

print("Critical benchmarks:", len(ROWS))

print("Total checks:", len(CHECKS))
print("Passed:", sum(CHECKS))
print("Failed:", len(CHECKS)-sum(CHECKS))

print(
    "Maximum absolute critical energy:",
    max(abs(r["epsilon_fem"]) for r in ROWS),
)

print(
    "Maximum weighted L2 error:",
    max(r["weighted_l2_error"] for r in ROWS),
)

print(
    "Minimum fidelity:",
    min(r["fidelity"] for r in ROWS),
)

print(
    "Maximum direct scaled dual residual:",
    max(
        r["direct_scaled_dual_residual"]
        for r in ROWS
    ),
)

print(
    "Maximum FEM scaled dual residual:",
    max(
        r["fem_scaled_dual_residual"]
        for r in ROWS
    ),
)

print("CSV:", path)

print(
    "STATUS:",
    "PASS" if all(CHECKS) else "FAIL",
)

print("="*90)

if not all(CHECKS):
    raise SystemExit(1)

