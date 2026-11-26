#!/usr/bin/env python3
"""
E16 - Euclidean limit and recovery of the
conventional Tan-Inkson quantum ring.

Project: Elastic Quantum Ring
Manuscript: axioms-4742896

A: Exact Euclidean reference
B: Spectral limit
C: Wavefunction limit
D: Spectral spacing
E: Angular degeneracy
F: Numerical convergence
G: Physical energy minima
"""

from pathlib import Path
from functools import lru_cache
import sys
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.special import (
    eval_genlaguerre,
    gammaln,
)

from scipy.integrate import quad

from scipy.optimize import (
    minimize_scalar,
)

from numpy.polynomial.legendre import (
    leggauss,
)

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

from src.spectral_solver import (
    solve_spectrum,
    count_nodes,
)

from E14_fixed_physical_potential import (
    physical_parameters,
)

TAB = ROOT/"results"/"tables"
FIG = ROOT/"results"/"figures"

TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

MASS = 1.0

N_SCAN = 4800
N_FINAL = 9600

N_STATES = 3

DELTAS = [
    0.0, 0.25, 4.0, 9.0
]

BETAS = [
    0.3,
    0.1,
    0.05,
    0.02,
    0.01,
    0.005,
    0.001,
]

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
]

CHECKS = []
AUDIT = []


# ============================================================
# UTILITIES
# ============================================================

def section(title):

    print()
    print("="*90)
    print(title)
    print("="*90)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append(passed)

    AUDIT.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
    })

    if not passed:
        print("FAIL:", name)

    return passed


def save_csv(name, rows):

    path = TAB/name

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    print("CSV:", path)


# ============================================================
# EXACT EUCLIDEAN SOLUTION
# ============================================================

def euclidean_energy(delta, ell, k, nr):

    a1, a2 = physical_parameters(delta)

    nu = np.sqrt(
        ell*ell + delta
    )

    return (
        k*k/(2*MASS)

        + np.sqrt(2*a2/MASS)
        * (2*nr+1+nu)

        - 2*np.sqrt(a1*a2)
    )


def euclidean_radial(rho, delta, ell, nr):

    _, a2 = physical_parameters(delta)

    omega = np.sqrt(
        2*MASS*a2
    )

    nu = np.sqrt(
        ell*ell+delta
    )

    rho = np.asarray(rho)

    log_norm = 0.5*(

        np.log(2.0)

        + (nu+1)*np.log(omega)

        + gammaln(nr+1)

        - gammaln(nr+nu+1)

    )

    y = omega*rho*rho

    return (

        np.exp(log_norm)

        * rho**nu

        * np.exp(-0.5*y)

        * eval_genlaguerre(
            nr,nu,y
        )

    )


def euclidean_mean_rho2(
    delta,ell,nr
):

    _,a2 = physical_parameters(delta)

    omega = np.sqrt(
        2*MASS*a2
    )

    nu = np.sqrt(
        ell*ell+delta
    )

    return (
        2*nr+nu+1
    )/omega


# ============================================================
# DEFECT SPECTRUM AT FIXED PHYSICAL POTENTIAL
# ============================================================

def physical_outer_radius(
    delta,ell,k,beta
):

    _,a2 = physical_parameters(delta)

    omega = np.sqrt(
        2*MASS*a2
    )

    G = (ell-k*beta)**2

    return max(

        8.0,

        np.sqrt(100/omega),

        4*((delta+G)/omega**2)**0.25,

        beta+6/np.sqrt(omega),

    )


def solve_defect(
    delta,
    beta,
    ell=0,
    k=0.0,
    N=N_SCAN,
    X=None,
):

    if beta<=0:
        raise ValueError("beta must be positive")

    a1,a2 = physical_parameters(delta)

    q = np.sqrt(
        2*MASS*a2
    )*beta**2

    gamma = ell-k*beta

    G = gamma**2

    if X is None:

        rho_max = physical_outer_radius(
            delta,ell,k,beta
        )

        X = rho_max/beta

    result = solve_spectrum(

        delta=delta,
        q=q,
        gamma_squared=G,

        n_states=N_STATES,

        n_elements=N,
        x_max=X,

        boundary="neumann",

        quadrature_order=8,
        tol=1e-11,

    )

    energies = (

        k*k/(2*MASS)

        + result.energies
        /(2*MASS*beta**2)

    )

    return result,energies


# ============================================================
# WAVEFUNCTION COMPARISON
# ============================================================

def compare_wavefunctions(
    result,
    delta,
    beta,
    ell,
    nr,
):

    u = result.u

    R = result.wavefunctions[nr]

    h = np.diff(u)

    p,w = leggauss(16)

    uq = (

        (u[:-1]+u[1:])[:,None]/2

        + h[:,None]*p[None,:]/2

    )

    Rq = (

        R[:-1,None]*(1-p)/2

        + R[1:,None]*(1+p)/2

    )

    du = h[:,None]*w[None,:]/2

    sh = np.sinh(uq)
    ch = np.cosh(uq)

    rho = beta*ch

    Rflat = euclidean_radial(
        rho,delta,ell,nr
    )

    # Both states are mapped into
    # the common Hilbert space L2(du).

    psi_defect = sh*Rq

    psi_flat = (

        beta

        * np.sqrt(ch*sh)

        * Rflat

    )

    norm_defect = np.sum(
        du*psi_defect**2
    )

    norm_flat_domain = np.sum(
        du*psi_flat**2
    )

    overlap = np.sum(

        du

        * psi_defect

        * psi_flat

    )/np.sqrt(norm_defect)

    phase = (
        1.0 if overlap>=0 else -1.0
    )

    missing_flat_probability = max(

        1-norm_flat_domain,

        0.0,

    )

    weighted_error = np.sqrt(

        np.sum(

            du

            * (

                phase*psi_defect
                /np.sqrt(norm_defect)

                - psi_flat

            )**2

        )

        + missing_flat_probability

    )

    mean_rho = np.sum(

        du*psi_defect**2*rho

    )/norm_defect

    mean_rho2 = np.sum(

        du*psi_defect**2*rho**2

    )/norm_defect

    return {

        "norm_defect": norm_defect,

        "norm_flat_domain":
            norm_flat_domain,

        "missing_flat_probability":
            missing_flat_probability,

        "fidelity": overlap**2,

        "weighted_l2_error":
            weighted_error,

        "mean_rho": mean_rho,

        "mean_rho2": mean_rho2,

        "sigma_rho":

            np.sqrt(
                max(
                    mean_rho2-mean_rho**2,
                    0.0,
                )
            ),

    }


# ============================================================
# E16A - EUCLIDEAN REFERENCE VALIDATION
# ============================================================

def experiment_A():

    section("E16A - EXACT EUCLIDEAN REFERENCE")

    rows = []

    for delta in DELTAS:

        a1,a2 = physical_parameters(delta)

        for ell in [0,1,2]:

            nu = np.sqrt(
                ell*ell+delta
            )

            for nr in range(N_STATES):

                R = lambda rho: euclidean_radial(
                    rho,delta,ell,nr
                )

                norm,_ = quad(

                    lambda rho:
                        rho*R(rho)**2,

                    0,np.inf,

                    epsabs=1e-11,
                    epsrel=1e-11,

                    limit=500,

                )

                moment,_ = quad(

                    lambda rho:
                        rho**3*R(rho)**2,

                    0,np.inf,

                    epsabs=1e-11,
                    epsrel=1e-11,

                    limit=500,

                )

                exact_moment = (
                    euclidean_mean_rho2(
                        delta,ell,nr
                    )
                )

                energy = euclidean_energy(
                    delta,ell,0,nr
                )

                E_reverse = euclidean_energy(
                    delta,-ell,0,nr
                )

                label = (
                    f"A delta={delta} "
                    f"ell={ell} nr={nr}"
                )

                check(
                    label+" normalization",
                    abs(norm-1)<1e-9,
                )

                check(
                    label+" exact radial moment",
                    abs(moment-exact_moment)
                    /max(1,exact_moment)<1e-9,
                )

                check(
                    label+" angular degeneracy",
                    abs(energy-E_reverse)<1e-12,
                )

                check(
                    label+" positive energy",
                    energy>0,
                )

                rows.append({

                    "delta":delta,

                    "a1":a1,
                    "a2":a2,

                    "ell":ell,
                    "nu":nu,

                    "radial_index":nr,

                    "energy_exact":energy,

                    "norm":norm,

                    "mean_rho2_numeric":moment,

                    "mean_rho2_exact":
                        exact_moment,

                })

            # Orthogonality of exact radial states.

            for nr1 in range(N_STATES):

                for nr2 in range(nr1+1,N_STATES):

                    overlap,_ = quad(

                        lambda rho:

                            rho

                            * euclidean_radial(
                                rho,delta,ell,nr1
                            )

                            * euclidean_radial(
                                rho,delta,ell,nr2
                            ),

                        0,np.inf,

                        epsabs=1e-11,
                        epsrel=1e-11,

                        limit=500,

                    )

                    check(

                        f"A orthogonality "
                        f"{delta} {ell} {nr1} {nr2}",

                        abs(overlap)<1e-9,

                    )

    save_csv(
        "E16A_exact_euclidean_reference.csv",
        rows,
    )

    return rows


# ============================================================
# E16B/C/D - SPECTRUM AND WAVEFUNCTION LIMIT
# ============================================================

def experiment_BCD():

    section(
        "E16B/C/D - EUCLIDEAN SPECTRAL LIMIT"
    )

    rows = []

    sectors = [

        (0,0.0),

        (1,0.0),

        (2,0.0),

        (1,0.7),

    ]

    for delta in DELTAS:

        _,a2 = physical_parameters(delta)

        spacing_exact = (
            2*np.sqrt(2*a2/MASS)
        )

        for ell,k in sectors:

            print()

            print(
                f"delta={delta:g}, "
                f"ell={ell}, k={k:g}"
            )

            for beta in BETAS:

                result,E = solve_defect(

                    delta,beta,ell,k,

                    N=N_SCAN,

                )

                label = (
                    f"BCD {delta} "
                    f"{ell} {k} {beta}"
                )

                check(

                    label+" ordering",

                    np.all(np.diff(E)>0),

                )

                check(

                    label+" residual",

                    np.max(
                        result.residuals
                    )<1e-6,

                )

                check(

                    label+" orthogonality",

                    result.orthogonality_error
                    <1e-9,

                )

                for nr in range(N_STATES):

                    exact = euclidean_energy(
                        delta,ell,k,nr
                    )

                    relative_error = abs(
                        E[nr]-exact
                    )/abs(exact)

                    obs = compare_wavefunctions(

                        result,
                        delta,
                        beta,
                        ell,
                        nr,

                    )

                    moment_exact = (
                        euclidean_mean_rho2(
                            delta,ell,nr
                        )
                    )

                    moment_error = abs(

                        obs["mean_rho2"]

                        -moment_exact

                    )/moment_exact

                    spacing = (

                        E[nr+1]-E[nr]

                        if nr<N_STATES-1

                        else np.nan

                    )

                    spacing_error = abs(

                        spacing-spacing_exact

                    )/spacing_exact

                    check(

                        label+f" nodes {nr}",

                        count_nodes(
                            result,nr
                        )==nr,

                    )

                    check(

                        label+f" normalization {nr}",

                        abs(
                            obs["norm_defect"]-1
                        )<1e-9,

                    )

                    check(

                        label+f" fidelity range {nr}",

                        0<=obs["fidelity"]<=1+1e-8,

                    )

                    # Check the limiting behavior
                    # only at the smallest defect.

                    if beta==BETAS[-1]:

                        check(

                            label+f" Euclidean energy {nr}",

                            relative_error<1e-2,

                        )

                        check(

                            label+f" Euclidean fidelity {nr}",

                            obs["fidelity"]>0.999,

                        )

                        check(

                            label+f" Euclidean moment {nr}",

                            moment_error<1e-2,

                        )

                        if nr<N_STATES-1:

                            check(

                                label+f" Euclidean spacing {nr}",

                                spacing_error<1e-2,

                            )

                    rows.append({

                        "delta":delta,

                        "beta":beta,

                        "ell":ell,

                        "k":k,

                        "radial_index":nr,

                        "energy_defect":E[nr],

                        "energy_euclidean":exact,

                        "signed_energy_difference":
                            E[nr]-exact,

                        "relative_energy_error":
                            relative_error,

                        "spacing":spacing,

                        "spacing_euclidean":
                            spacing_exact,

                        "relative_spacing_error":
                            spacing_error,

                        "mean_rho2_euclidean":
                            moment_exact,

                        "relative_moment_error":
                            moment_error,

                        **obs,

                        "n_elements":
                            result.n_elements,

                        "x_max":
                            result.x_max,

                        "rho_max":
                            beta*result.x_max,

                    })

                print(

                    f"beta={beta:.6f} "

                    f"E0={E[0]:.10f} "

                    f"E0_exact="

                    f"{euclidean_energy(delta,ell,k,0):.10f}"

                )

    save_csv(
        "E16BCD_euclidean_limit.csv",
        rows,
    )

    return rows


# ============================================================
# E16E - ANGULAR DEGENERACY
# ============================================================

def experiment_E():

    section("E16E - RECOVERY OF ANGULAR DEGENERACY")

    rows = []

    for delta in [0.25,4.0,9.0]:

        for ell in [1,2]:

            k = 0.7

            for beta in BETAS:

                first,Eplus = solve_defect(
                    delta,beta,ell,k
                )

                second,Eminus = solve_defect(

                    delta,beta,-ell,k,

                    X=first.x_max,

                )

                # Simultaneous reversal.

                _,Ereverse = solve_defect(

                    delta,beta,-ell,-k,

                    X=first.x_max,

                )

                exact = euclidean_energy(
                    delta,ell,k,0
                )

                error = np.max(

                    abs(Eplus-Ereverse)

                    /np.maximum(
                        abs(Eplus),1.0
                    )

                )

                check(

                    f"E reversal "
                    f"{delta} {ell} {beta}",

                    error<1e-8,

                )

                for nr in range(N_STATES):

                    reference = euclidean_energy(
                        delta,ell,k,nr
                    )

                    splitting = (

                        Eplus[nr]

                        - Eminus[nr]

                    )

                    relative_splitting = (
                        abs(splitting)/abs(reference)
                    )

                    if beta==BETAS[-1]:

                        check(

                            f"E degeneracy "
                            f"{delta} {ell} {nr}",

                            relative_splitting<1e-2,

                        )

                    rows.append({

                        "delta":delta,

                        "beta":beta,

                        "ell":ell,
                        "k":k,

                        "radial_index":nr,

                        "energy_plus_ell":
                            Eplus[nr],

                        "energy_minus_ell":
                            Eminus[nr],

                        "signed_splitting":
                            splitting,

                        "relative_splitting":
                            relative_splitting,

                        "energy_euclidean":
                            reference,

                        "reversal_error":error,

                    })

    save_csv(
        "E16E_angular_degeneracy.csv",
        rows,
    )

    return rows


# ============================================================
# E16F - MESH AND DOMAIN CONVERGENCE
# ============================================================

def experiment_F():

    section(
        "E16F - SMALL-DEFECT NUMERICAL CONVERGENCE"
    )

    rows = []

    cases = [

        (0.0,0.001,0,0.0),

        (0.25,0.001,0,0.0),

        (4.0,0.001,0,0.0),

        (9.0,0.001,0,0.0),

        (4.0,0.001,1,0.7),

        (4.0,0.001,2,0.0),

        (0.25,0.01,0,0.0),

        (9.0,0.01,1,0.7),

    ]

    for index,(delta,beta,ell,k) in enumerate(
        cases,start=1
    ):

        coarse,Ec = solve_defect(

            delta,beta,ell,k,

            N=2400,

        )

        X = coarse.x_max

        fine,Ef = solve_defect(

            delta,beta,ell,k,

            N=4800,X=X,

        )

        finest,Eff = solve_defect(

            delta,beta,ell,k,

            N=9600,X=X,

        )

        ref = (
            4*Eff-Ef
        )/3

        # Preserve mesh spacing when
        # enlarging the physical domain.

        h = np.arccosh(X)/9600

        N_large = int(

            np.ceil(
                np.arccosh(1.25*X)/h
            )

        )

        X_large = np.cosh(
            N_large*h
        )

        _,E_large = solve_defect(

            delta,beta,ell,k,

            N=N_large,

            X=X_large,

        )

        for nr in range(N_STATES):

            scale = abs(ref[nr])

            mesh_error = abs(

                Ef[nr]-ref[nr]

            )/scale

            domain_error = abs(

                E_large[nr]-Eff[nr]

            )/scale

            d1 = abs(Ec[nr]-Ef[nr])

            d2 = abs(Ef[nr]-Eff[nr])

            order = (

                np.log2(d1/d2)

                if d1>0 and d2>0

                else np.nan

            )

            label = f"F{index} nr={nr}"

            check(

                label+" mesh accuracy",

                mesh_error<5e-5,

            )

            check(

                label+" domain stability",

                domain_error<1e-6,

            )

            check(

                label+" convergence order",

                1.7<order<2.3,

            )

            check(

                label+" nodes",

                count_nodes(
                    finest,nr
                )==nr,

            )

            rows.append({

                "case":index,

                "delta":delta,

                "beta":beta,

                "ell":ell,
                "k":k,

                "radial_index":nr,

                "energy_2400":Ec[nr],

                "energy_4800":Ef[nr],

                "energy_9600":Eff[nr],

                "energy_richardson":ref[nr],

                "mesh_error":mesh_error,

                "domain_error":domain_error,

                "observed_order":order,

            })

        print(

            f"F{index:02d}: "

            f"delta={delta:g}, "

            f"beta={beta:g}, "

            f"ell={ell}, k={k:g}"

        )

    save_csv(
        "E16F_small_defect_convergence.csv",
        rows,
    )

    return rows


# ============================================================
# E16G - PHYSICAL ENERGY MINIMA
# ============================================================

def experiment_G():

    section("E16G - PHYSICAL ENERGY MINIMA")

    rows = []

    for delta in [0.25,4.0,9.0]:

        @lru_cache(maxsize=512)
        def energy(beta,N):

            _,E = solve_defect(

                delta,float(beta),

                N=N,

            )

            return float(E[0])

        beta_grid = np.geomspace(
            0.01,3.0,81
        )

        energies = np.array([

            energy(float(beta),4800)

            for beta in beta_grid

        ])

        candidates = []

        for i in range(
            1,len(beta_grid)-1
        ):

            if (

                energies[i]<energies[i-1]

                and energies[i]<energies[i+1]

            ):

                candidates.append(i)

        exact_zero = euclidean_energy(
            delta,0,0,0
        )

        if not candidates:

            i = np.argmin(energies)

            print(

                f"delta={delta:g}: "

                "no interior minimum detected; "

                f"lowest sampled beta="

                f"{beta_grid[i]:.8f}"

            )

            rows.append({

                "delta":delta,

                "minimum_type":"grid_only",

                "beta_min_4800":
                    beta_grid[i],

                "beta_min_9600":
                    np.nan,

                "energy_min_4800":
                    energies[i],

                "energy_min_9600":
                    np.nan,

                "energy_euclidean":
                    exact_zero,

                "difference_from_euclidean_percent":

                    100*(energies[i]/exact_zero-1),

                "beta_resolution_difference":
                    np.nan,

                "energy_resolution_difference":
                    np.nan,

            })

            continue

        for i in candidates:

            bounds = (

                beta_grid[i-1],

                beta_grid[i+1],

            )

            coarse = minimize_scalar(

                lambda b: energy(
                    float(b),4800
                ),

                bounds=bounds,

                method="bounded",

                options={
                    "xatol":1e-7
                },

            )

            fine = minimize_scalar(

                lambda b: energy(
                    float(b),9600
                ),

                bounds=bounds,

                method="bounded",

                options={
                    "xatol":1e-7
                },

            )

            beta_difference = abs(

                coarse.x-fine.x

            )

            energy_difference = abs(

                coarse.fun-fine.fun

            )/abs(fine.fun)

            step = 0.005*fine.x

            Eleft = energy(
                float(fine.x-step),
                9600,
            )

            Eright = energy(
                float(fine.x+step),
                9600,
            )

            check(

                f"G optimizer delta={delta}",

                coarse.success
                and fine.success,

            )

            check(

                f"G local minimum delta={delta}",

                fine.fun<Eleft
                and fine.fun<Eright,

            )

            check(

                f"G minimum position delta={delta}",

                beta_difference<1e-3,

            )

            check(

                f"G minimum energy delta={delta}",

                energy_difference<1e-5,

            )

            suppression = (

                100

                * (fine.fun/exact_zero-1)

            )

            print(

                f"delta={delta:g}: "

                f"beta_min={fine.x:.10f}, "

                f"E_min={fine.fun:.10f}, "

                f"E_euclidean={exact_zero:.10f}, "

                f"relative_change={suppression:.6f}%"

            )

            rows.append({

                "delta":delta,

                "minimum_type":"refined_local",

                "beta_min_4800":
                    coarse.x,

                "beta_min_9600":
                    fine.x,

                "energy_min_4800":
                    coarse.fun,

                "energy_min_9600":
                    fine.fun,

                "energy_euclidean":
                    exact_zero,

                "difference_from_euclidean_percent":
                    suppression,

                "beta_resolution_difference":
                    beta_difference,

                "energy_resolution_difference":
                    energy_difference,

            })

    save_csv(
        "E16G_physical_energy_minima.csv",
        rows,
    )

    return rows


# ============================================================
# FIGURES
# ============================================================

def save_figure(fig,name):

    for ext in ["pdf","png"]:

        path = FIG/f"{name}.{ext}"

        fig.savefig(

            path,

            dpi=400,

            bbox_inches="tight",

            pad_inches=0.12,

        )

        print(path)

    plt.close(fig)


def plot_euclidean_limit(rows):

    fig,axes = plt.subplots(

        1,2,

        figsize=(11.5,5.0),

    )

    for delta,color in zip(
        DELTAS,COLORS
    ):

        selected = [

            r for r in rows

            if r["delta"]==delta

            and r["ell"]==0

            and r["k"]==0

            and r["radial_index"]==0

        ]

        b = [
            r["beta"]
            for r in selected
        ]

        ratio = [

            r["energy_defect"]

            /r["energy_euclidean"]

            for r in selected

        ]

        error = [

            max(
                r["relative_energy_error"],
                1e-16,
            )

            for r in selected

        ]

        axes[0].semilogx(

            b,ratio,

            color=color,

            marker="o",

            lw=1.9,

            label=rf"$\delta={delta:g}$",

        )

        axes[1].loglog(

            b,error,

            color=color,

            marker="o",

            lw=1.9,

        )

    axes[0].axhline(

        1,color="0.4",ls="--",

    )

    axes[0].set_ylabel(

        r"$E_0(\beta)/E_0(0)$"

    )

    axes[1].set_ylabel(

        "Relative eigenvalue error"

    )

    axes[0].set_title(
        "(a) Energy recovery"
    )

    axes[1].set_title(
        "(b) Relative deviation"
    )

    for ax in axes:

        ax.set_xlabel(
            r"$\beta/L_0$"
        )

        ax.grid(
            alpha=0.18,
            which="both",
        )

    handles,labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.subplots_adjust(

        left=0.10,right=0.98,

        bottom=0.15,top=0.76,

        wspace=0.32,

    )

    fig.suptitle(

        "Recovery of the Euclidean spectrum",

        y=0.98,

    )

    fig.legend(

        handles,labels,

        loc="upper center",

        bbox_to_anchor=(0.5,0.91),

        ncol=4,

        frameon=False,

    )

    save_figure(

        fig,

        "fig36_euclidean_energy_limit",

    )


def plot_wavefunction_limit():

    fig,axes = plt.subplots(

        1,3,

        figsize=(13.5,5.0),

    )

    delta = 4.0
    ell = 0

    rho = np.linspace(
        0,5,6000
    )

    for nr,ax in enumerate(axes):

        Rflat = euclidean_radial(

            rho,delta,ell,nr

        )

        ax.plot(

            rho,

            rho*Rflat**2,

            "k--",

            lw=2,

            label="Euclidean exact",

        )

        for beta,color in zip(

            [0.3,0.1,0.01],

            COLORS,

        ):

            result,_ = solve_defect(

                delta,beta,ell,

                N=N_FINAL,

            )

            P = np.zeros_like(rho)

            mask = (

                (rho>=beta)

                & (rho<=beta*result.x_max)

            )

            u = np.arccosh(
                rho[mask]/beta
            )

            R = np.interp(

                u,

                result.u,

                result.wavefunctions[nr],

            )

            # P_rho(rho) d rho = P_x(x) dx

            P[mask] = (

                np.sinh(u)

                *R**2/beta

            )

            ax.plot(

                rho,P,

                color=color,

                lw=1.8,

                label=rf"$\beta={beta:g}$",

            )

        ax.set_title(
            rf"$n_r={nr}$"
        )

        ax.set_xlabel(
            r"$\rho/L_0$"
        )

        ax.set_ylabel(
            r"$P_\rho(\rho)$"
        )

        ax.grid(alpha=0.15)

    handles,labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.subplots_adjust(

        left=0.07,right=0.98,

        bottom=0.15,top=0.76,

        wspace=0.32,

    )

    fig.suptitle(

        "Recovery of Euclidean probability densities",

        y=0.98,

    )

    fig.legend(

        handles,labels,

        loc="upper center",

        bbox_to_anchor=(0.5,0.91),

        ncol=4,frameon=False,

    )

    save_figure(

        fig,

        "fig37_euclidean_wavefunction_limit",

    )


def plot_angular_degeneracy(rows):

    fig,axes = plt.subplots(

        1,2,

        figsize=(11.0,5.0),

    )

    for ax,ell in zip(

        axes,[1,2]

    ):

        for delta,color in zip(

            [0.25,4.0,9.0],

            COLORS,

        ):

            selected = [

                r for r in rows

                if r["delta"]==delta

                and r["ell"]==ell

                and r["radial_index"]==0

            ]

            ax.loglog(

                [r["beta"] for r in selected],

                [

                    max(
                        r["relative_splitting"],
                        1e-16,
                    )

                    for r in selected

                ],

                color=color,

                marker="o",

                lw=1.8,

                label=rf"$\delta={delta:g}$",

            )

        ax.set_title(
            rf"$|l|={ell}$"
        )

        ax.set_xlabel(
            r"$\beta/L_0$"
        )

        ax.set_ylabel(

            "Relative angular splitting"

        )

        ax.grid(

            alpha=0.18,

            which="both",

        )

        ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(

        fig,

        "fig38_euclidean_angular_degeneracy",

    )


def plot_minima(rows):

    fig,ax = plt.subplots(

        figsize=(8.5,5.3)

    )

    beta_grid = np.geomspace(
        0.03,1.2,100
    )

    for delta,color in zip(

        [0.25,4.0,9.0],

        COLORS,

    ):

        E0 = euclidean_energy(
            delta,0,0,0
        )

        energies = []

        for beta in beta_grid:

            _,E = solve_defect(

                delta,beta,

                N=4800,

            )

            energies.append(
                E[0]/E0
            )

        ax.semilogx(

            beta_grid,

            energies,

            color=color,

            lw=2,

            label=rf"$\delta={delta:g}$",

        )

        for r in rows:

            if (

                r["delta"]==delta

                and r["minimum_type"]
                =="refined_local"

            ):

                ax.scatter(

                    r["beta_min_9600"],

                    r["energy_min_9600"]/E0,

                    color=color,

                    s=65,

                    marker="o",

                    zorder=5,

                )

    ax.axhline(

        1,color="0.4",ls="--",

        label="Euclidean reference",

    )

    ax.set_xlabel(
        r"$\beta/L_0$"
    )

    ax.set_ylabel(
        r"$E_0(\beta)/E_0(0)$"
    )

    ax.grid(alpha=0.18)

    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(

        fig,

        "fig39_defect_energy_minima",

    )


# ============================================================
# MAIN
# ============================================================

if __name__=="__main__":

    plt.rcParams.update({

        "font.size":11,

        "mathtext.fontset":"stix",

        "font.family":"DejaVu Sans",

        "pdf.fonttype":42,

    })

    A = experiment_A()

    BCD = experiment_BCD()

    E = experiment_E()

    F = experiment_F()

    G = experiment_G()

    save_csv(

        "E16_summary_checks.csv",

        AUDIT,

    )

    final = [

        r for r in BCD

        if r["beta"]==BETAS[-1]

    ]

    final_deg = [

        r for r in E

        if r["beta"]==BETAS[-1]

    ]

    section("E16 SUMMARY")

    print(
        "Exact Euclidean benchmarks:",
        len(A),
    )

    print(
        "Euclidean spectral records:",
        len(BCD),
    )

    print(
        "Smallest-defect benchmarks:",
        len(final),
    )

    print(
        "Angular degeneracy records:",
        len(E),
    )

    print(
        "Convergence benchmarks:",
        len(F),
    )

    print(
        "Refined local minima:",
        sum(
            r["minimum_type"]=="refined_local"
            for r in G
        ),
    )

    print(
        "Maximum final energy error:",
        max(
            r["relative_energy_error"]
            for r in final
        ),
    )

    print(
        "Maximum final L2 error:",
        max(
            r["weighted_l2_error"]
            for r in final
        ),
    )

    print(
        "Minimum final fidelity:",
        min(
            r["fidelity"]
            for r in final
        ),
    )

    print(
        "Maximum final spacing error:",
        max(

            r["relative_spacing_error"]

            for r in final

            if np.isfinite(
                r["relative_spacing_error"]
            )

        ),
    )

    print(
        "Maximum final moment error:",
        max(
            r["relative_moment_error"]
            for r in final
        ),
    )

    print(
        "Maximum final angular splitting:",
        max(
            r["relative_splitting"]
            for r in final_deg
        ),
    )

    print(
        "Maximum mesh error:",
        max(
            r["mesh_error"]
            for r in F
        ),
    )

    print(
        "Maximum domain error:",
        max(
            r["domain_error"]
            for r in F
        ),
    )

    print(
        "Minimum convergence order:",
        min(
            r["observed_order"]
            for r in F
        ),
    )

    print(
        "Maximum convergence order:",
        max(
            r["observed_order"]
            for r in F
        ),
    )

    print()

    print(
        "Total checks:",
        len(CHECKS),
    )

    print(
        "Passed:",
        sum(CHECKS),
    )

    print(
        "Failed:",
        len(CHECKS)-sum(CHECKS),
    )

    print(

        "STATUS:",

        "PASS" if all(CHECKS)
        else "FAIL",

    )

    print("="*90)

    if not all(CHECKS):

        print("FAILED CHECKS:")

        for r in AUDIT:

            if r["status"]=="FAIL":

                print(r["test"])

        raise SystemExit(1)

    plot_euclidean_limit(BCD)

    plot_wavefunction_limit()

    plot_angular_degeneracy(E)

    plot_minima(G)

    print("E16 FIGURE EXPORT: PASS")

