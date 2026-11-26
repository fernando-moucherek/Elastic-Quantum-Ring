#!/usr/bin/env python3
"""
E14 - Isolated geometrical defect dependence.

Project: Elastic Quantum Ring
Manuscript: axioms-4742896

A: polynomial scaling
B: fixed physical potential
C: comparison of Hamiltonian families
D: physical radial localization
E: Hellmann-Feynman derivative with respect to beta
F: angular-longitudinal coupling

Units: hbar = mass = reference length = 1.
"""

from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.spectral_solver import (
    solve_spectrum,
    count_nodes,
)

TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"

TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

MASS = 1.0
BETA_REF = 1.0

N_SCAN = 2400
N_FINAL = 4800
N_STATES = 5

DELTAS = [0.25, 4.0, 9.0]

BETAS = np.unique(
    np.r_[
        np.geomspace(0.3, 3.0, 61),
        1.0,
    ]
)

CHECKS = []
AUDIT = []

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
]


# ============================================================
# UTILITIES
# ============================================================

def section(title):

    print()
    print("=" * 90)
    print(title)
    print("=" * 90)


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


def save_csv(filename, rows):

    path = TAB / filename

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    print("CSV:", path)


def s_parameter(delta):

    return (
        1 + np.sqrt(1 + 4*delta)
    ) / 2


def physical_parameters(delta):

    s = s_parameter(delta)

    a1 = delta / (2*MASS)

    a2 = (
        s*s
        / (2*MASS*BETA_REF**4)
    )

    return a1, a2


def domain(delta, q, G):

    return max(
        12.0,
        np.sqrt(100.0/q),
        4*(delta/q**2)**0.25,
        4*(G/q**2)**0.25,
    )


# ============================================================
# PHYSICAL HAMILTONIAN
# ============================================================

def solve_physical(
    delta,
    beta,
    ell=0,
    k=0.0,
    family="fixed",
    N=N_SCAN,
    X=None,
):

    if beta <= 0:
        raise ValueError("beta must be positive")

    a1, a2_ref = physical_parameters(delta)

    if family == "fixed":

        a2 = a2_ref

    elif family == "polynomial":

        if ell != 0 or k != 0:

            raise ValueError(
                "Polynomial comparison uses ell=k=0"
            )

        a2 = (
            a2_ref
            * (BETA_REF/beta)**4
        )

    else:
        raise ValueError("Unknown family")

    q = np.sqrt(2*MASS*a2)*beta**2

    gamma = ell-k*beta
    G = gamma**2

    if X is None:

        X = domain(delta,q,G)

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
        / (2*MASS*beta**2)
    )

    return {

        "result": result,

        "energies": energies,

        "beta": beta,

        "a1": a1,
        "a2": a2,

        "q": q,
        "gamma": gamma,
        "G": G,

        "ell": ell,
        "k": k,

        "family": family,

    }


def audit(data, label):

    result = data["result"]

    E = data["energies"]

    check(
        label+" finite positive energies",
        np.all(np.isfinite(E))
        and np.all(E>0),
    )

    check(
        label+" spectral ordering",
        np.all(np.diff(E)>0),
    )

    check(
        label+" node sequence",
        [
            count_nodes(result,i)
            for i in range(N_STATES)
        ] == list(range(N_STATES)),
    )

    check(
        label+" matrix residual",
        np.max(result.residuals)<1e-7,
    )

    check(
        label+" orthogonality",
        result.orthogonality_error<1e-9,
    )


# ============================================================
# WEIGHTED RADIAL OBSERVABLES
# ============================================================

def observables(data, nr):

    result = data["result"]

    beta = data["beta"]

    u = result.u
    R = result.wavefunctions[nr]

    h = np.diff(u)

    p,w = leggauss(12)

    uq = (
        (u[:-1]+u[1:])[:,None]/2
        +h[:,None]*p[None,:]/2
    )

    Rq = (
        R[:-1,None]*(1-p)/2
        +R[1:,None]*(1+p)/2
    )

    du = h[:,None]*w[None,:]/2

    xq = np.cosh(uq)

    density = (
        np.sinh(uq)**2 * Rq**2
    )

    norm = np.sum(du*density)

    def expect(f):

        return (
            np.sum(du*density*f)
            / norm
        )

    mean_x = expect(xq)
    mean_x2 = expect(xq**2)

    sigma_x = np.sqrt(
        max(mean_x2-mean_x**2,0)
    )

    mean_angular = np.sum(
        du*Rq**2
    )/norm

    # Probability in a partial radial interval.

    def partial_probability(x_upper):

        uc = min(
            np.arccosh(x_upper),
            u[-1],
        )

        left = u[:-1]
        right = np.minimum(u[1:],uc)

        active = right>left

        a = left[active]
        b = right[active]

        hc = b-a

        uq_c = (
            (a+b)[:,None]/2
            +hc[:,None]*p[None,:]/2
        )

        Rq_c = np.interp(
            uq_c.ravel(),u,R
        ).reshape(uq_c.shape)

        return np.sum(
            hc[:,None]*w[None,:]/2
            *np.sinh(uq_c)**2
            *Rq_c**2
        )/norm

    return {

        "norm": norm,

        "mean_x": mean_x,
        "mean_x2": mean_x2,
        "sigma_x": sigma_x,

        "mean_rho": beta*mean_x,

        "sigma_rho": beta*sigma_x,

        "mean_distance_from_core":
            beta*(mean_x-1),

        "mean_angular_operator":
            mean_angular,

        "Pcore_relative":
            partial_probability(1.5),

        # Fixed physical shell:
        # beta < rho < beta + 0.5 L0

        "Pcore_fixed_width":
            partial_probability(
                1+0.5/beta
            ),

    }


def spectrum_rows(data):

    result = data["result"]

    rows = []

    for nr in range(N_STATES):

        obs = observables(data,nr)

        label = (
            f"delta={result.delta:g} "
            f"beta={data['beta']:.6g} "
            f"nr={nr} {data['family']}"
        )

        check(
            label+" normalization",
            abs(obs["norm"]-1)<1e-9,
        )

        check(
            label+" radial domain",
            obs["mean_rho"]>data["beta"],
        )

        check(
            label+" probabilities",
            all(
                -1e-12<=obs[key]<=1+1e-12
                for key in [
                    "Pcore_relative",
                    "Pcore_fixed_width",
                ]
            ),
        )

        rows.append({

            "family":data["family"],

            "delta":result.delta,

            "beta":data["beta"],

            "a1":data["a1"],
            "a2":data["a2"],

            "q":data["q"],

            "ell":data["ell"],
            "k":data["k"],

            "gamma":data["gamma"],

            "gamma_squared":data["G"],

            "radial_index":nr,

            "epsilon":result.energies[nr],

            "energy":data["energies"][nr],

            "transverse_energy":
                result.energies[nr]
                /(2*MASS*data["beta"]**2),

            "next_spacing":

                data["energies"][nr+1]
                -data["energies"][nr]

                if nr<N_STATES-1
                else np.nan,

            **obs,

            "N":result.n_elements,
            "x_max":result.x_max,

        })

    return rows


# ============================================================
# E14A - POLYNOMIAL SCALING
# ============================================================

def experiment_A():

    section("E14A - POLYNOMIAL SCALING")

    rows = []

    for delta in DELTAS:

        s = s_parameter(delta)

        epsilon_exact = s*(
            2*s+2-2*np.sqrt(delta)
        )

        beta_values = [
            0.3,0.5,0.75,1.0,1.5,2.0,3.0
        ]

        energies = []
        a2_values = []

        for beta in beta_values:

            data = solve_physical(

                delta,beta,

                family="polynomial",

                N=N_FINAL,

            )

            audit(
                data,
                f"A delta={delta} beta={beta}",
            )

            exact = (
                epsilon_exact
                /(2*MASS*beta**2)
            )

            numerical = data["energies"][0]

            error = abs(
                numerical-exact
            )/abs(exact)

            check(
                f"A exact energy {delta} {beta}",
                error<1e-6,
            )

            check(
                f"A polynomial tuning {delta} {beta}",
                abs(data["q"]-s)<1e-12,
            )

            energies.append(numerical)
            a2_values.append(data["a2"])

            rows.append({

                "delta":delta,

                "beta":beta,

                "q":data["q"],
                "a2":data["a2"],

                "energy_exact":exact,

                "energy_fem":numerical,

                "relative_error":error,

            })

        slope_E = np.polyfit(
            np.log(beta_values),
            np.log(energies),
            1,
        )[0]

        slope_a2 = np.polyfit(
            np.log(beta_values),
            np.log(a2_values),
            1,
        )[0]

        check(
            f"A energy scaling delta={delta}",
            abs(slope_E+2)<1e-8,
        )

        check(
            f"A confinement scaling delta={delta}",
            abs(slope_a2+4)<1e-12,
        )

        print(
            f"delta={delta:g}: "
            f"slope_E={slope_E:.10f}, "
            f"slope_a2={slope_a2:.10f}"
        )

    save_csv(
        "E14A_polynomial_scaling.csv",
        rows,
    )

    return rows


# ============================================================
# E14B AND E14D - FIXED POTENTIAL
# ============================================================

def experiment_B():

    section("E14B - FIXED PHYSICAL POTENTIAL")

    rows = []

    for delta in DELTAS:

        a1,a2 = physical_parameters(delta)

        for beta in BETAS:

            data = solve_physical(
                delta,beta
            )

            audit(
                data,
                f"B delta={delta} beta={beta:g}",
            )

            check(
                "Fixed physical confinement",
                data["a2"]==a2,
            )

            rows.extend(
                spectrum_rows(data)
            )

        print(
            f"delta={delta:g}, "
            f"a1={a1:.8f}, a2={a2:.8f}, "
            f"configurations={len(BETAS)}"
        )

    save_csv(
        "E14B_fixed_potential_spectrum.csv",
        rows,
    )

    fields = [

        "delta",
        "beta",
        "a1",
        "a2",
        "radial_index",
        "mean_x",
        "sigma_x",
        "mean_rho",
        "sigma_rho",
        "mean_distance_from_core",
        "Pcore_relative",
        "Pcore_fixed_width",

    ]

    spatial = [
        {key:r[key] for key in fields}
        for r in rows
    ]

    save_csv(
        "E14D_physical_localization.csv",
        spatial,
    )

    return rows


# ============================================================
# E14C - DIRECT FAMILY COMPARISON
# ============================================================

def experiment_C(B):

    section("E14C - HAMILTONIAN FAMILY COMPARISON")

    rows = []

    for r in B:

        if r["radial_index"]!=0:
            continue

        delta = r["delta"]
        beta = r["beta"]

        s = s_parameter(delta)

        E_pol = s*(
            2*s+2-2*np.sqrt(delta)
        )/(2*MASS*beta**2)

        E_fixed = r["energy"]

        difference = (
            E_fixed-E_pol
        )/E_pol

        rows.append({

            "delta":delta,

            "beta":beta,

            "q_fixed":r["q"],

            "q_polynomial":s,

            "a2_fixed":r["a2"],

            "a2_polynomial":
                s*s/(2*MASS*beta**4),

            "energy_fixed":E_fixed,

            "energy_polynomial":E_pol,

            "relative_difference":
                difference,

            "percent_difference":
                100*difference,

        })

        if beta==BETA_REF:

            check(
                f"C matching reference delta={delta}",
                abs(difference)<1e-5,
            )

    save_csv(
        "E14C_family_comparison.csv",
        rows,
    )

    print()

    print(
        f"{'delta':>8}"
        f"{'beta':>10}"
        f"{'E_fixed':>16}"
        f"{'E_polynomial':>16}"
        f"{'Difference (%)':>18}"
    )

    # Explicit representative values.

    for delta in DELTAS:

        for beta in [0.3,0.5,1.0,2.0,3.0]:

            data = solve_physical(
                delta,beta,N=N_FINAL
            )

            s = s_parameter(delta)

            Epol = s*(
                2*s+2-2*np.sqrt(delta)
            )/(2*MASS*beta**2)

            Efix = data["energies"][0]

            print(
                f"{delta:8.2f}"
                f"{beta:10.3f}"
                f"{Efix:16.8f}"
                f"{Epol:16.8f}"
                f"{100*(Efix/Epol-1):18.6f}"
            )

    return rows


# ============================================================
# E14E - PHYSICAL HELLMANN-FEYNMAN DERIVATIVE
# ============================================================

def experiment_E():

    section("E14E - DEFECT ENERGY DERIVATIVE")

    cases = [

        (0.25,0.4,0,0.0),
        (4.0,0.5,0,0.0),
        (4.0,1.0,0,0.0),
        (4.0,2.0,0,0.0),
        (9.0,2.5,0,0.0),

        (4.0,0.5,1,1.0),
        (4.0,1.0,1,1.0),
        (4.0,1.5,1,1.0),
        (4.0,2.0,2,0.5),
        (9.0,1.0,-1,1.0),

    ]

    rows = []

    for index,(delta,beta,ell,k) in enumerate(
        cases,start=1
    ):

        initial = solve_physical(
            delta,beta,ell,k,N=N_FINAL
        )

        X = 1.1*initial["result"].x_max

        central = solve_physical(
            delta,beta,ell,k,
            N=N_FINAL,X=X,
        )

        derivatives = []

        step = 1e-4*beta

        for h in [step,step/2]:

            plus = solve_physical(
                delta,beta+h,ell,k,
                N=N_FINAL,X=X,
            )

            minus = solve_physical(
                delta,beta-h,ell,k,
                N=N_FINAL,X=X,
            )

            derivatives.append(
                (
                    plus["energies"]
                    -minus["energies"]
                )/(2*h)
            )

        derivative_fd = (
            4*derivatives[1]
            -derivatives[0]
        )/3

        q = central["q"]
        gamma = central["gamma"]

        for nr in range(N_STATES):

            o = observables(central,nr)

            eps = central[
                "result"
            ].energies[nr]

            term_geometry = (
                -eps/(MASS*beta**3)
            )

            term_confinement = (
                2*q*q*o["mean_x2"]
                -2*q*np.sqrt(delta)
            )/(MASS*beta**3)

            term_angular = (
                -k*gamma
                *o["mean_angular_operator"]
                /(MASS*beta**2)
            )

            derivative_hf = (
                term_geometry
                +term_confinement
                +term_angular
            )

            scale = max(
                1.0,abs(derivative_hf)
            )

            error = abs(
                derivative_fd[nr]
                -derivative_hf
            )/scale

            stability = abs(
                derivatives[1][nr]
                -derivatives[0][nr]
            )/scale

            label = (
                f"E{index} nr={nr}"
            )

            p1 = check(
                label+" HF agreement",
                error<5e-5,
            )

            p2 = check(
                label+" FD stability",
                stability<5e-5,
            )

            rows.append({

                "case":index,

                "delta":delta,

                "beta":beta,

                "ell":ell,
                "k":k,

                "radial_index":nr,

                "energy":
                    central["energies"][nr],

                "geometry_term":
                    term_geometry,

                "confinement_term":
                    term_confinement,

                "angular_term":
                    term_angular,

                "derivative_HF":
                    derivative_hf,

                "derivative_FD":
                    derivative_fd[nr],

                "scaled_error":
                    error,

                "FD_stability":
                    stability,

                "status":
                    "PASS" if p1 and p2
                    else "FAIL",

            })

        print(
            f"E{index:02d}: "
            f"delta={delta:g}, "
            f"beta={beta:g}, "
            f"ell={ell}, k={k:g}"
        )

    save_csv(
        "E14E_defect_hellmann_feynman.csv",
        rows,
    )

    return rows


# ============================================================
# E14F - ANGULAR-LONGITUDINAL COUPLING
# ============================================================

def experiment_F():

    section("E14F - COUPLED PHYSICAL SPECTRA")

    rows = []

    delta = 4.0

    sectors = [

        (0,0.0),
        (0,1.0),
        (1,1.0),
        (-1,1.0),
        (2,1.0),

    ]

    for ell,k in sectors:

        for beta in BETAS:

            data = solve_physical(
                delta,beta,ell,k
            )

            audit(
                data,
                f"F ell={ell} k={k} beta={beta:g}",
            )

            rows.extend(
                spectrum_rows(data)
            )

        print(
            f"ell={ell}, k={k:g}: completed"
        )

    # Symmetry E(ell,k)=E(-ell,-k).

    for beta in [0.3,0.5,1.0,2.0,3.0]:

        first = solve_physical(
            delta,beta,1,1.0,
            N=N_FINAL,
        )

        second = solve_physical(
            delta,beta,-1,-1.0,
            N=N_FINAL,
        )

        error = np.max(
            abs(
                first["energies"]
                -second["energies"]
            )
            /abs(first["energies"])
        )

        check(
            f"F simultaneous reversal beta={beta}",
            error<1e-8,
        )

    # At gamma=0, the transverse spectrum
    # agrees with the uncoupled sector.

    for ell,k,beta in [

        (1,1.0,1.0),
        (2,1.0,2.0),
        (1,0.5,2.0),

    ]:

        coupled = solve_physical(
            delta,beta,ell,k,
            N=N_FINAL,
        )

        uncoupled = solve_physical(
            delta,beta,0,0,
            N=N_FINAL,
        )

        transverse = (
            coupled["energies"]
            -k*k/(2*MASS)
        )

        error = np.max(
            abs(
                transverse
                -uncoupled["energies"]
            )
            /abs(uncoupled["energies"])
        )

        check(
            f"F angular cancellation {ell} {k}",
            error<1e-8,
        )

    save_csv(
        "E14F_coupled_spectra.csv",
        rows,
    )

    return rows


# ============================================================
# E14G - MESH AND DOMAIN VERIFICATION
# ============================================================

def experiment_G():

    section("E14G - NUMERICAL CONVERGENCE")

    rows = []

    cases = [

        (0.25,0.3,0,0.0),
        (0.25,3.0,0,0.0),

        (4.0,0.3,0,0.0),
        (4.0,1.0,0,0.0),
        (4.0,3.0,0,0.0),

        (9.0,0.3,0,0.0),
        (9.0,3.0,0,0.0),

        (4.0,1.0,1,1.0),
        (4.0,2.0,2,1.0),
        (4.0,3.0,-1,1.0),

    ]

    for index,(delta,beta,ell,k) in enumerate(
        cases,start=1
    ):

        coarse = solve_physical(
            delta,beta,ell,k,
            N=N_SCAN,
        )

        X = coarse["result"].x_max

        fine = solve_physical(
            delta,beta,ell,k,
            N=N_FINAL,X=X,
        )

        finest = solve_physical(
            delta,beta,ell,k,
            N=2*N_FINAL,X=X,
        )

        h = np.arccosh(X)/(2*N_FINAL)

        N_large = int(
            np.ceil(
                np.arccosh(1.25*X)/h
            )
        )

        X_large = np.cosh(N_large*h)

        extended = solve_physical(

            delta,beta,ell,k,

            N=N_large,X=X_large,

        )

        ref = (
            4*finest["energies"]
            -fine["energies"]
        )/3

        for nr in range(N_STATES):

            scale = abs(ref[nr])

            mesh_error = abs(
                fine["energies"][nr]-ref[nr]
            )/scale

            domain_error = abs(
                extended["energies"][nr]
                -finest["energies"][nr]
            )/scale

            d1 = abs(
                coarse["energies"][nr]
                -fine["energies"][nr]
            )

            d2 = abs(
                fine["energies"][nr]
                -finest["energies"][nr]
            )

            order = (
                np.log2(d1/d2)
                if d1>0 and d2>0
                else np.nan
            )

            label = f"G{index} nr={nr}"

            check(
                label+" mesh accuracy",
                mesh_error<2e-5,
            )

            check(
                label+" domain stability",
                domain_error<1e-6,
            )

            check(
                label+" convergence order",
                1.7<=order<=2.3,
            )

            check(
                label+" radial index",
                count_nodes(
                    finest["result"],nr
                )==nr,
            )

            rows.append({

                "case":index,

                "delta":delta,

                "beta":beta,

                "ell":ell,
                "k":k,

                "radial_index":nr,

                "energy_2400":
                    coarse["energies"][nr],

                "energy_4800":
                    fine["energies"][nr],

                "energy_9600":
                    finest["energies"][nr],

                "energy_richardson":
                    ref[nr],

                "estimated_error_4800":
                    mesh_error,

                "domain_error":
                    domain_error,

                "observed_order":
                    order,

            })

        print(
            f"G{index:02d}: "
            f"delta={delta:g}, "
            f"beta={beta:g}, "
            f"ell={ell}, k={k:g}"
        )

    save_csv(
        "E14G_convergence.csv",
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


def plot_comparison(C):

    fig,axes = plt.subplots(
        1,3,figsize=(13.5,4.8)
    )

    for ax,delta in zip(axes,DELTAS):

        rows = [
            r for r in C
            if r["delta"]==delta
        ]

        b = [
            r["beta"] for r in rows
        ]

        ax.loglog(

            b,

            [r["energy_fixed"] for r in rows],

            color=COLORS[0],

            lw=2.2,

            label="Fixed physical potential",

        )

        ax.loglog(

            b,

            [
                r["energy_polynomial"]
                for r in rows
            ],

            color=COLORS[1],

            lw=2.0,ls="--",

            label="Tuned polynomial family",

        )

        ax.axvline(
            1,color="0.5",ls=":"
        )

        ax.set_title(
            rf"$\delta={delta:g}$"
        )

        ax.set_xlabel(
            r"$\beta/L_0$"
        )

        ax.set_ylabel(r"$E_0$")

        ax.grid(
            alpha=0.18,which="both"
        )

    handles,labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.08,right=0.98,
        bottom=0.15,top=0.76,
        wspace=0.32,
    )

    fig.suptitle(
        "Fixed potential versus polynomial tuning",
        y=0.98,
    )

    fig.legend(
        handles,labels,
        loc="upper center",
        bbox_to_anchor=(0.5,0.91),
        ncol=2,frameon=False,
    )

    save_figure(
        fig,
        "fig27_physical_vs_polynomial_scaling",
    )


def plot_spectrum(B):

    fig,axes = plt.subplots(
        1,3,figsize=(13.5,4.8)
    )

    for ax,delta in zip(axes,DELTAS):

        for nr in range(N_STATES):

            rows = [

                r for r in B

                if r["delta"]==delta
                and r["radial_index"]==nr

            ]

            ax.plot(

                [r["beta"] for r in rows],

                [r["energy"] for r in rows],

                color=COLORS[nr],

                lw=1.8,

                label=rf"$n_r={nr}$",

            )

        ax.set_xscale("log")

        ax.set_title(
            rf"$\delta={delta:g}$"
        )

        ax.set_xlabel(r"$\beta/L_0$")
        ax.set_ylabel(r"$E_{n_r}$")

        ax.grid(alpha=0.18)

    handles,labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.08,right=0.98,
        bottom=0.15,top=0.76,
        wspace=0.32,
    )

    fig.suptitle(
        "Physical spectra at fixed confinement",
        y=0.98,
    )

    fig.legend(
        handles,labels,
        loc="upper center",
        bbox_to_anchor=(0.5,0.91),
        ncol=5,frameon=False,
    )

    save_figure(
        fig,
        "fig28_fixed_physical_spectrum",
    )


def plot_localization(B):

    fig,axes = plt.subplots(
        2,2,figsize=(10.5,8.0)
    )

    metrics = [

        ("mean_x",r"$\langle x\rangle$"),

        ("mean_rho",
         r"$\langle\rho\rangle/L_0$"),

        ("sigma_rho",
         r"$\sigma_\rho/L_0$"),

        ("Pcore_fixed_width",
         "Fixed-width near-core probability"),

    ]

    for ax,(key,ylabel) in zip(
        axes.flat,metrics
    ):

        for delta,color in zip(
            DELTAS,COLORS
        ):

            rows = [

                r for r in B

                if r["delta"]==delta
                and r["radial_index"]==0

            ]

            ax.plot(

                [r["beta"] for r in rows],

                [r[key] for r in rows],

                color=color,lw=2,

                label=rf"$\delta={delta:g}$",

            )

        ax.set_xlabel(r"$\beta/L_0$")
        ax.set_ylabel(ylabel)

        ax.set_xscale("log")
        ax.grid(alpha=0.18)

    handles,labels = (
        axes[0,0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.12,right=0.98,
        bottom=0.10,top=0.84,
        wspace=0.34,hspace=0.35,
    )

    fig.suptitle(
        "Physical radial localization",
        y=0.98,
    )

    fig.legend(
        handles,labels,
        loc="upper center",
        bbox_to_anchor=(0.5,0.935),
        ncol=3,frameon=False,
    )

    save_figure(
        fig,
        "fig29_defect_physical_localization",
    )


def plot_derivative(E):

    fig,axes = plt.subplots(
        1,2,figsize=(11.5,5.1)
    )

    for nr in range(N_STATES):

        rows = [
            r for r in E
            if r["radial_index"]==nr
        ]

        axes[0].scatter(

            [r["derivative_HF"] for r in rows],

            [r["derivative_FD"] for r in rows],

            color=COLORS[nr],

            s=32,

            label=rf"$n_r={nr}$",

        )

        axes[1].scatter(

            [r["beta"] for r in rows],

            [
                max(r["scaled_error"],1e-16)
                for r in rows
            ],

            color=COLORS[nr],

            s=32,

        )

    values = [
        r["derivative_HF"]
        for r in E
    ]

    lo,hi = min(values),max(values)

    axes[0].plot(
        [lo,hi],[lo,hi],
        "k--",lw=1,
    )

    axes[0].set_xlabel(
        "Hellmann-Feynman derivative"
    )

    axes[0].set_ylabel(
        "Finite-difference derivative"
    )

    axes[0].set_title("(a) Agreement")

    axes[1].set_yscale("log")

    axes[1].axhline(
        5e-5,color="0.4",ls="--"
    )

    axes[1].set_xlabel(r"$\beta/L_0$")

    axes[1].set_ylabel("Scaled error")

    axes[1].set_title("(b) Numerical accuracy")

    for ax in axes:

        ax.grid(alpha=0.18)

    handles,labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.10,right=0.98,
        bottom=0.16,top=0.76,
        wspace=0.33,
    )

    fig.suptitle(
        "Physical defect derivative validation",
        y=0.98,
    )

    fig.legend(
        handles,labels,
        loc="upper center",
        bbox_to_anchor=(0.5,0.91),
        ncol=5,frameon=False,
    )

    save_figure(
        fig,
        "fig30_defect_hellmann_feynman",
    )


def plot_coupled(F):

    fig,axes = plt.subplots(
        1,2,figsize=(11.5,5.2)
    )

    sectors = sorted(
        set(
            (r["ell"],r["k"])
            for r in F
        )
    )

    for color,(ell,k) in zip(
        COLORS,sectors
    ):

        rows = [

            r for r in F

            if r["ell"]==ell
            and r["k"]==k
            and r["radial_index"]==0

        ]

        beta = [
            r["beta"] for r in rows
        ]

        label = (
            rf"$l={ell},\ k={k:g}$"
        )

        axes[0].plot(

            beta,

            [r["energy"] for r in rows],

            color=color,lw=2,

            label=label,

        )

        axes[1].plot(

            beta,

            [
                r["gamma_squared"]
                for r in rows
            ],

            color=color,lw=2,

        )

    axes[0].set_ylabel(r"$E_0$")

    axes[1].set_ylabel(
        r"$(l-k\beta)^2$"
    )

    axes[0].set_title(
        "(a) Physical ground-state energy"
    )

    axes[1].set_title(
        "(b) Effective angular coupling"
    )

    for ax in axes:

        ax.set_xlabel(r"$\beta/L_0$")

        ax.grid(alpha=0.18)

    handles,labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.subplots_adjust(
        left=0.09,right=0.98,
        bottom=0.15,top=0.75,
        wspace=0.30,
    )

    fig.suptitle(
        r"Angular-longitudinal coupling at fixed $a_1,a_2$",
        y=0.98,
    )

    fig.legend(
        handles,labels,
        loc="upper center",
        bbox_to_anchor=(0.5,0.91),
        ncol=5,frameon=False,
    )

    save_figure(
        fig,
        "fig31_defect_angular_coupling",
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

    B = experiment_B()

    C = experiment_C(B)

    E = experiment_E()

    F = experiment_F()

    G = experiment_G()

    save_csv(
        "E14_summary_checks.csv",
        AUDIT,
    )

    section("E14 SUMMARY")

    print(
        "Polynomial benchmarks:",
        len(A),
    )

    print(
        "Fixed-potential configurations:",
        len(B)//N_STATES,
    )

    print(
        "Fixed-potential spectral records:",
        len(B),
    )

    print(
        "Family comparisons:",
        len(C),
    )

    print(
        "Physical localization records:",
        len(B),
    )

    print(
        "Defect HF comparisons:",
        len(E),
    )

    print(
        "Coupled spectral records:",
        len(F),
    )

    print(
        "Convergence benchmarks:",
        len(G),
    )

    print(
        "Maximum polynomial energy error:",
        max(
            r["relative_error"]
            for r in A
        ),
    )

    print(
        "Maximum family difference (%):",
        max(
            abs(r["percent_difference"])
            for r in C
        ),
    )

    print(
        "Maximum defect HF error:",
        max(
            r["scaled_error"]
            for r in E
        ),
    )

    print(
        "Maximum FD instability:",
        max(
            r["FD_stability"]
            for r in E
        ),
    )

    print(
        "Maximum mesh error estimate:",
        max(
            r["estimated_error_4800"]
            for r in G
        ),
    )

    print(
        "Maximum domain error:",
        max(
            r["domain_error"]
            for r in G
        ),
    )

    print(
        "Minimum observed convergence order:",
        min(
            r["observed_order"]
            for r in G
        ),
    )

    print(
        "Maximum observed convergence order:",
        max(
            r["observed_order"]
            for r in G
        ),
    )

    print()

    print("Total checks:",len(CHECKS))

    print("Passed:",sum(CHECKS))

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

    plot_comparison(C)

    plot_spectrum(B)

    plot_localization(B)

    plot_derivative(E)

    plot_coupled(F)

    print("E14 FIGURE EXPORT: PASS")

