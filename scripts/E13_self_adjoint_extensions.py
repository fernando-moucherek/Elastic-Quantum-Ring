#!/usr/bin/env python3
"""
E13 - Self-adjoint boundary extensions.

A: Neumann versus Dirichlet
B: Robin spectral scan
C: Critical Robin coupling
D: Boundary Hellmann-Feynman
E: Mesh and domain convergence
F: Spatial probability redistribution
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

from src.robin_solver import (
    solve_boundary_spectrum,
    critical_robin_parameter,
)

from src.spectral_solver import (
    count_nodes,
    solve_spectrum,
)

TAB = ROOT/"results"/"tables"
FIG = ROOT/"results"/"figures"

TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

N_SCAN = 2400
N_FINAL = 4800
N_STATES = 5

CASES = [

    ("C1", 0.25, 1.0, 0.0),
    ("C2", 4.0, 1.0, 0.0),
    ("C3", 9.0, 1.0, 0.0),
    ("C4", 4.0, 1.0, 4.0),

]

COLORS = [

    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",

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

        "status":
            "PASS" if passed else "FAIL",

    })

    if not passed:

        print("FAIL:", name)

    return passed


def save_csv(filename, rows):

    path = TAB/filename

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(rows[0]),

        )

        writer.writeheader()
        writer.writerows(rows)

    print("CSV:", path)


def domain(delta, q, G):

    return max(

        12.0,

        np.sqrt(80.0/q),

        4*(delta/q**2)**0.25,

        4*(G/q**2)**0.25,

    )


def solve(

    delta, q, G,

    boundary="neumann",

    lam=0.0,

    N=N_FINAL,

    X=None,

):

    if X is None:

        X = domain(delta, q, G)

    return solve_boundary_spectrum(

        delta=delta,

        q=q,

        gamma_squared=G,

        boundary=boundary,

        robin_lambda=lam,

        n_states=N_STATES,

        n_elements=N,

        x_max=X,

        quadrature_order=8,

    )


def audit(result, label):

    E = result.energies

    nodes = [

        count_nodes(result, nr)

        for nr in range(N_STATES)

    ]

    tests = [

        np.all(np.isfinite(E)),

        np.all(np.diff(E)>0),

        nodes == list(range(N_STATES)),

        np.max(result.residuals)<1e-6,

        result.orthogonality_error<1e-9,

        np.all(
            result.wavefunctions[:,-1]==0
        ),

        np.count_nonzero(E < -1e-8)<=1,

    ]

    names = [

        "finite energies",
        "spectral ordering",
        "node sequence",
        "matrix residual",
        "orthogonality",
        "outer boundary",
        "negative eigenvalue count",

    ]

    for name, condition in zip(names, tests):

        check(
            label+" "+name,
            condition,
        )

    if result.boundary == "dirichlet":

        check(

            label+" Dirichlet boundary",

            np.all(
                result.wavefunctions[:,0]==0
            ),

        )


# ============================================================
# INDEPENDENT SPATIAL OBSERVABLES
# ============================================================

def observables(result, nr):

    u = result.u

    R = result.wavefunctions[nr]

    h = np.diff(u)

    points, weights = leggauss(12)

    uq = (

        (u[:-1]+u[1:])[:,None]/2

        +h[:,None]*points[None,:]/2

    )

    Rq = (

        R[:-1,None]*(1-points)/2

        +R[1:,None]*(1+points)/2

    )

    du = h[:,None]*weights[None,:]/2

    density = np.sinh(uq)**2*Rq**2

    norm = np.sum(du*density)

    xq = np.cosh(uq)

    mean_x = np.sum(
        du*density*xq
    )/norm

    mean_x2 = np.sum(
        du*density*xq**2
    )/norm

    sigma = np.sqrt(

        max(mean_x2-mean_x**2, 0)

    )

    # Partial-element integration of Pcore.

    u_core = np.arccosh(1.5)

    left = u[:-1]

    right = np.minimum(u[1:],u_core)

    active = right>left

    a = left[active]

    b = right[active]

    hc = b-a

    uc = (

        (a+b)[:,None]/2

        +hc[:,None]*points[None,:]/2

    )

    Rc = np.interp(

        uc.ravel(), u, R

    ).reshape(uc.shape)

    pcore = np.sum(

        hc[:,None]*weights[None,:]/2

        *np.sinh(uc)**2

        *Rc**2

    )/norm

    return {

        "norm": norm,

        "mean_x": mean_x,

        "sigma_x": sigma,

        "near_core_probability": pcore,

        "boundary_density": R[0]**2/norm,

    }


# ============================================================
# E13A - NEUMANN VERSUS DIRICHLET
# ============================================================

def experiment_A():

    section(
        "E13A - NEUMANN VERSUS DIRICHLET"
    )

    rows = []

    for name, delta, q, G in CASES:

        N, _ = solve(
            delta,q,G,
            boundary="neumann",
        )

        D, _ = solve(
            delta,q,G,
            boundary="dirichlet",
        )

        R0, _ = solve(
            delta,q,G,
            boundary="robin",
            lam=0,
        )

        old = solve_spectrum(

            delta=delta,
            q=q,
            gamma_squared=G,

            n_states=N_STATES,

            n_elements=N_FINAL,

            x_max=domain(delta,q,G),

            boundary="neumann",

            quadrature_order=8,

            tol=1e-11,

        )

        audit(N,name+" Neumann")

        audit(D,name+" Dirichlet")

        check(

            name+" old/new solver agreement",

            np.max(
                abs(N.energies-old.energies)
                /abs(N.energies)
            )<1e-8,

        )

        check(

            name+" Robin zero equals Neumann",

            np.max(
                abs(R0.energies-N.energies)
                /abs(N.energies)
            )<1e-8,

        )

        check(

            name+" Dirichlet above Neumann",

            np.all(D.energies>N.energies),

        )

        check(

            name+" spectral interlacing",

            np.all(
                D.energies[:-1]
                <N.energies[1:]
            ),

        )

        print()
        print(
            f"{name}: delta={delta:g}, "
            f"q={q:g}, G={G:g}"
        )

        print(

            f"{'nr':>4}"
            f"{'Neumann':>17}"
            f"{'Dirichlet':>17}"
            f"{'Shift (%)':>15}"

        )

        for nr in range(N_STATES):

            shift = (

                D.energies[nr]-N.energies[nr]

            )

            percent = (

                100*shift/N.energies[nr]

            )

            print(

                f"{nr:4d}"
                f"{N.energies[nr]:17.9f}"
                f"{D.energies[nr]:17.9f}"
                f"{percent:15.6f}"

            )

            rows.append({

                "case":name,

                "delta":delta,

                "q":q,

                "gamma_squared":G,

                "radial_index":nr,

                "epsilon_neumann":
                    N.energies[nr],

                "epsilon_dirichlet":
                    D.energies[nr],

                "absolute_shift":shift,

                "percent_shift":percent,

            })

    save_csv(

        "E13A_boundary_comparison.csv",

        rows,

    )

    return rows


# ============================================================
# E13B - ROBIN SPECTRAL SCAN
# ============================================================

def experiment_B():

    section(
        "E13B - ROBIN SPECTRAL SCAN"
    )

    rows = []

    for name,delta,q,G in CASES:

        X = domain(delta,q,G)

        critical = critical_robin_parameter(

            delta,q,G,

            n_elements=N_SCAN,

            x_max=X,

        )

        negative_limit = 1.5*critical

        grid = np.unique(

            np.concatenate([

                np.linspace(
                    negative_limit,0,31
                ),

                np.linspace(0,5,31),

                [10,20,50,100,1000],

            ])

        )

        D,_ = solve(

            delta,q,G,

            boundary="dirichlet",

            N=N_SCAN,

            X=X,

        )

        energies = []

        for lam in grid:

            result, shift = solve(

                delta,q,G,

                boundary="robin",

                lam=lam,

                N=N_SCAN,

                X=X,

            )

            audit(

                result,

                f"B {name} lambda={lam:.7g}",

            )

            E = result.energies

            energies.append(E.copy())

            check(

                f"B {name} lambda={lam:.7g} upper bound",

                np.all(E<D.energies+1e-8),

            )

            check(

                f"B {name} lambda={lam:.7g} interlacing",

                np.all(
                    D.energies[:-1]<E[1:]+1e-8
                ),

            )

            for nr in range(N_STATES):

                rows.append({

                    "case":name,

                    "delta":delta,

                    "q":q,

                    "gamma_squared":G,

                    "lambda":lam,

                    "lambda_critical":critical,

                    "radial_index":nr,

                    "epsilon":E[nr],

                    "epsilon_dirichlet":
                        D.energies[nr],

                    "spectral_shift":shift,

                    "matrix_residual":
                        result.residuals[nr],

                })

        energies = np.asarray(energies)

        check(

            name+" Robin monotonicity",

            np.all(
                np.diff(energies,axis=0)>-1e-8
            ),

        )

        selected = [

            r for r in rows

            if r["case"]==name

            and r["radial_index"]==0

        ]

        E10 = next(

            r["epsilon"] for r in selected

            if r["lambda"]==10

        )

        E1000 = next(

            r["epsilon"] for r in selected

            if r["lambda"]==1000

        )

        check(

            name+" Dirichlet limit approach",

            abs(E1000-D.energies[0])

            <abs(E10-D.energies[0]),

        )

        print(

            f"{name}: configurations={len(grid)}, "

            f"lambda_critical={critical:.8f}, "

            "monotonicity checked"

        )

    save_csv(

        "E13B_robin_spectral_scan.csv",

        rows,

    )

    return rows


# ============================================================
# E13C - CRITICAL ROBIN COUPLING
# ============================================================

def experiment_C():

    section(

        "E13C - CRITICAL ROBIN COUPLING"

    )

    rows = []

    for name,delta,q,G in CASES:

        X = domain(delta,q,G)

        lc_coarse = critical_robin_parameter(

            delta,q,G,

            n_elements=N_SCAN,

            x_max=X,

        )

        lc = critical_robin_parameter(

            delta,q,G,

            n_elements=N_FINAL,

            x_max=X,

        )

        error = abs(

            lc-lc_coarse

        )/abs(lc)

        check(

            name+" critical parameter convergence",

            error<1e-4,

        )

        print()

        print(

            f"{name}: lambda_crit={lc:.12f}"

        )

        for factor in [

            0.90,
            0.99,
            1.00,
            1.01,
            1.10,
            1.50,

        ]:

            lam = factor*lc

            result,shift = solve(

                delta,q,G,

                boundary="robin",

                lam=lam,

                N=N_FINAL,

                X=X,

            )

            audit(

                result,

                f"C {name} factor={factor}",

            )

            E = result.energies

            if factor<1:

                expected = E[0]>0

            elif factor==1:

                expected = abs(E[0])<1e-7

            else:

                expected = E[0]<0

            check(

                f"{name} factor={factor} sign transition",

                expected,

            )

            check(

                f"{name} factor={factor} excited positivity",

                np.all(E[1:]>0),

            )

            print(

                f"factor={factor:5.2f} "

                f"lambda={lam:13.7f} "

                f"ground={E[0]:14.8e}"

            )

            rows.append({

                "case":name,

                "delta":delta,

                "q":q,

                "gamma_squared":G,

                "lambda_critical_2400":lc_coarse,

                "lambda_critical_4800":lc,

                "critical_relative_difference":error,

                "factor":factor,

                "lambda":lam,

                "epsilon_ground":E[0],

                "epsilon_first_excited":E[1],

                "negative_states":

                    np.count_nonzero(E < -1e-8),

                "spectral_shift":shift,

            })

    save_csv(

        "E13C_critical_robin.csv",

        rows,

    )

    return rows


# ============================================================
# E13D - BOUNDARY HELLMANN-FEYNMAN
# ============================================================

def experiment_D():

    section(

        "E13D - BOUNDARY HELLMANN-FEYNMAN"

    )

    rows = []

    for name,delta,q,G in CASES:

        X = domain(delta,q,G)

        lc = critical_robin_parameter(

            delta,q,G,

            n_elements=N_FINAL,

            x_max=X,

        )

        for lam in [

            1.2*lc,
            0.5*lc,
            0.0,
            1.0,
            5.0,

        ]:

            central,_ = solve(

                delta,q,G,

                boundary="robin",

                lam=lam,

                X=X,

            )

            step = 1e-4*max(abs(lam),1.0)

            derivatives = []

            for h in [step,step/2]:

                plus,_ = solve(

                    delta,q,G,

                    boundary="robin",

                    lam=lam+h,

                    X=X,

                )

                minus,_ = solve(

                    delta,q,G,

                    boundary="robin",

                    lam=lam-h,

                    X=X,

                )

                derivatives.append(

                    (plus.energies-minus.energies)

                    /(2*h)

                )

            fd = (

                4*derivatives[1]

                -derivatives[0]

            )/3

            for nr in range(N_STATES):

                hf = observables(

                    central,nr

                )["boundary_density"]

                error = abs(fd[nr]-hf)/max(

                    1.0,abs(hf)

                )

                stability = abs(

                    derivatives[1][nr]

                    -derivatives[0][nr]

                )/max(1.0,abs(hf))

                check(

                    f"HF {name} lam={lam:g} nr={nr}",

                    error<1e-4,

                )

                check(

                    f"HF stability {name} lam={lam:g} nr={nr}",

                    stability<1e-4,

                )

                check(

                    f"HF positivity {name} lam={lam:g} nr={nr}",

                    hf>=0 and fd[nr]>=-1e-7,

                )

                rows.append({

                    "case":name,

                    "delta":delta,

                    "q":q,

                    "gamma_squared":G,

                    "lambda":lam,

                    "radial_index":nr,

                    "derivative_FD":fd[nr],

                    "derivative_HF":hf,

                    "scaled_error":error,

                    "derivative_stability":
                        stability,

                })

    save_csv(

        "E13D_boundary_hellmann_feynman.csv",

        rows,

    )

    print(

        "Maximum boundary HF error:",

        max(r["scaled_error"] for r in rows),

    )

    return rows


# ============================================================
# E13E - NEGATIVE-ENERGY CONVERGENCE
# ============================================================

def experiment_E():

    section(

        "E13E - ATTRACTIVE ROBIN CONVERGENCE"

    )

    rows = []

    meshes = [600,1200,2400,4800,9600]

    for name,delta,q,G in CASES:

        X = domain(delta,q,G)

        lc = critical_robin_parameter(

            delta,q,G,

            n_elements=N_FINAL,

            x_max=X,

        )

        lam = 1.5*lc

        energies = []

        for N in meshes:

            result,shift = solve(

                delta,q,G,

                boundary="robin",

                lam=lam,

                N=N,

                X=X,

            )

            audit(

                result,

                f"E {name} N={N}",

            )

            energies.append(

                result.energies.copy()

            )

        energies = np.asarray(energies)

        ref = (

            4*energies[-1]

            -energies[-2]

        )/3

        # Exactly preserve mesh spacing in
        # the enlarged radial domain.

        u_max = np.arccosh(X)

        h = u_max/meshes[-1]

        N_large = int(

            np.ceil(

                np.arccosh(1.25*X)/h

            )

        )

        X_large = np.cosh(N_large*h)

        extended,_ = solve(

            delta,q,G,

            boundary="robin",

            lam=lam,

            N=N_large,

            X=X_large,

        )

        for nr in range(N_STATES):

            scale = max(

                abs(ref[nr]),1.0

            )

            mesh_error = abs(

                energies[-1,nr]-ref[nr]

            )/scale

            domain_error = abs(

                extended.energies[nr]

                -energies[-1,nr]

            )/scale

            d1 = abs(

                energies[-3,nr]

                -energies[-2,nr]

            )

            d2 = abs(

                energies[-2,nr]

                -energies[-1,nr]

            )

            order = (

                np.log2(d1/d2)

                if d1>0 and d2>0

                else np.nan

            )

            check(

                f"E {name} nr={nr} mesh error",

                mesh_error<1e-5,

            )

            check(

                f"E {name} nr={nr} domain error",

                domain_error<1e-6,

            )

            check(

                f"E {name} nr={nr} convergence order",

                1.7<=order<=2.3,

            )

            check(

                f"E {name} nr={nr} variational ordering",

                np.all(

                    np.diff(energies[:,nr])

                    <=1e-7

                ),

            )

            for i,N in enumerate(meshes):

                rows.append({

                    "case":name,

                    "delta":delta,

                    "q":q,

                    "gamma_squared":G,

                    "lambda":lam,

                    "radial_index":nr,

                    "N":N,

                    "epsilon":energies[i,nr],

                    "epsilon_richardson":ref[nr],

                    "scaled_mesh_error_final":

                        mesh_error,

                    "scaled_domain_error":

                        domain_error,

                    "observed_order_final":

                        order,

                })

        print(

            f"{name}: lambda={lam:.8f}, "

            f"E0={ref[0]:.10f}"

        )

    save_csv(

        "E13E_robin_convergence.csv",

        rows,

    )

    return rows


# ============================================================
# E13F - SPATIAL REDISTRIBUTION
# ============================================================

def experiment_F():

    section(

        "E13F - BOUNDARY-INDUCED REDISTRIBUTION"

    )

    rows = []

    profiles = []

    delta,q,G = 4.0,1.0,0.0

    lc = critical_robin_parameter(

        delta,q,G,

        n_elements=N_FINAL,

        x_max=domain(delta,q,G),

    )

    configurations = [

        ("Attractive Robin","robin",1.5*lc),

        ("Weak Robin","robin",0.5*lc),

        ("Neumann","neumann",0.0),

        ("Repulsive Robin","robin",5.0),

        ("Dirichlet","dirichlet",0.0),

    ]

    for label,bc,lam in configurations:

        result,_ = solve(

            delta,q,G,

            boundary=bc,

            lam=lam,

        )

        profiles.append((label,result))

        for nr in range(3):

            obs = observables(result,nr)

            check(

                label+f" nr={nr} normalization",

                abs(obs["norm"]-1)<1e-9,

            )

            check(

                label+f" nr={nr} core probability",

                0<=obs["near_core_probability"]<=1,

            )

            rows.append({

                "label":label,

                "boundary":bc,

                "lambda":lam,

                "delta":delta,

                "q":q,

                "gamma_squared":G,

                "radial_index":nr,

                "epsilon":result.energies[nr],

                **obs,

            })

    print()

    print(

        f"{'Boundary':>22}"

        f"{'Energy':>16}"

        f"{'Mean x':>13}"

        f"{'Sigma x':>13}"

        f"{'Pcore':>15}"

    )

    for r in rows:

        if r["radial_index"]==0:

            print(

                f"{r['label']:>22}"

                f"{r['epsilon']:16.8f}"

                f"{r['mean_x']:13.7f}"

                f"{r['sigma_x']:13.7f}"

                f"{r['near_core_probability']:15.7e}"

            )

    save_csv(

        "E13F_boundary_localization.csv",

        rows,

    )

    return rows,profiles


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


def plot_spectra(rows):

    fig,axes = plt.subplots(

        2,2,

        figsize=(11.5,8.0),

    )

    for ax,(name,delta,q,G) in zip(

        axes.flat,CASES

    ):

        for nr in range(N_STATES):

            selected = [

                r for r in rows

                if r["case"]==name

                and r["radial_index"]==nr

                and r["lambda"]<=20

            ]

            ax.plot(

                [r["lambda"] for r in selected],

                [r["epsilon"] for r in selected],

                color=COLORS[nr],

                lw=1.9,

                label=rf"$n_r={nr}$",

            )

            ax.axhline(

                selected[0]["epsilon_dirichlet"],

                color=COLORS[nr],

                ls=":",

                lw=0.9,

                alpha=0.6,

            )

        critical = selected[0]["lambda_critical"]

        ax.axvline(

            critical,

            color="0.4",

            ls="--",

            lw=1.0,

        )

        ax.axvline(

            0,color="0.6",lw=0.8,

        )

        ax.axhline(

            0,color="0.5",lw=0.8,

        )

        ax.set_title(

            rf"$\delta={delta:g},"

            rf"\ G={G:g},\ q={q:g}$"

        )

        ax.set_xlabel(r"$\lambda$")

        ax.set_ylabel(r"$\varepsilon_{n_r}$")

        ax.grid(alpha=0.15)

    handles,labels = (

        axes[0,0].get_legend_handles_labels()

    )

    fig.subplots_adjust(

        left=0.09,

        right=0.98,

        bottom=0.10,

        top=0.83,

        wspace=0.30,

        hspace=0.38,

    )

    fig.suptitle(

        "Spectral dependence on the self-adjoint extension",

        y=0.98,

    )

    fig.legend(

        handles,labels,

        loc="upper center",

        bbox_to_anchor=(0.5,0.93),

        ncol=5,

        frameon=False,

    )

    save_figure(

        fig,

        "fig24_robin_spectral_dependence",

    )


def plot_critical(rows):

    fig,ax = plt.subplots(

        figsize=(8.5,5.2)

    )

    for i,(name,delta,q,G) in enumerate(CASES):

        selected = [

            r for r in rows

            if r["case"]==name

        ]

        ax.plot(

            [r["factor"] for r in selected],

            [r["epsilon_ground"] for r in selected],

            marker="o",

            color=COLORS[i],

            lw=1.8,

            label=rf"$\delta={delta:g}, G={G:g}$",

        )

    ax.axvline(

        1,color="0.4",ls="--",

    )

    ax.axhline(

        0,color="0.4",lw=0.9,

    )

    ax.set_xlabel(

        r"$\lambda/\lambda_{\mathrm{crit}}$"

    )

    ax.set_ylabel(r"$\varepsilon_0$")

    ax.grid(alpha=0.18)

    ax.legend(frameon=False)

    fig.subplots_adjust(

        left=0.13,

        right=0.98,

        bottom=0.15,

        top=0.85,

    )

    fig.suptitle(

        "Emergence of negative transverse energy",

        y=0.96,

    )

    save_figure(

        fig,

        "fig25_critical_robin_transition",

    )


def plot_profiles(profiles):

    fig,axes = plt.subplots(

        1,2,figsize=(11.5,5.4),

    )

    x = np.linspace(1,6,8000)

    u = np.arccosh(x)

    for i,(label,result) in enumerate(profiles):

        R = np.interp(

            u,

            result.u,

            result.wavefunctions[0],

        )

        if R[np.argmax(abs(R))]<0:

            R = -R

        P = np.sqrt(x*x-1)*R**2

        axes[0].plot(

            x,R,

            color=COLORS[i],

            label=label,

            lw=2,

        )

        axes[1].plot(

            x,P,

            color=COLORS[i],

            lw=2,

        )

    axes[0].set_title("(a) Ground-state eigenfunctions")

    axes[1].set_title("(b) Radial probability densities")

    axes[0].set_ylabel(r"$R(x)$")

    axes[1].set_ylabel(r"$\mathcal{P}(x)$")

    for ax in axes:

        ax.axvspan(

            0.85,1,

            color="gray",

            alpha=0.13,

        )

        ax.axvline(

            1,color="0.4",ls="--",

        )

        ax.set_xlim(0.85,6)

        ax.set_xlabel(r"$x=\rho/|\beta|$")

        ax.grid(alpha=0.15)

    handles,labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.subplots_adjust(

        left=0.09,

        right=0.98,

        bottom=0.15,

        top=0.73,

        wspace=0.32,

    )

    fig.suptitle(

        r"Boundary-induced localization: "

        r"$\delta=4,\ q=1,\ G=0$",

        y=0.98,

    )

    fig.legend(

        handles,labels,

        loc="upper center",

        bbox_to_anchor=(0.5,0.92),

        ncol=3,

        frameon=False,

    )

    save_figure(

        fig,

        "fig26_boundary_probability_profiles",

    )


# ============================================================
# MAIN
# ============================================================

if __name__=="__main__":

    plt.rcParams.update({

        "font.size":11,

        "axes.labelsize":12,

        "mathtext.fontset":"stix",

        "font.family":"DejaVu Sans",

        "pdf.fonttype":42,

    })

    A = experiment_A()

    B = experiment_B()

    C = experiment_C()

    D = experiment_D()

    E = experiment_E()

    F,profiles = experiment_F()

    save_csv(

        "E13_summary_checks.csv",

        AUDIT,

    )

    section("E13 SUMMARY")

    print("Boundary comparisons:",len(A))

    print("Robin spectral records:",len(B))

    print("Critical transition records:",len(C))

    print("Boundary HF comparisons:",len(D))

    print("Convergence records:",len(E))

    print("Localization records:",len(F))

    print(

        "Maximum Neumann-Dirichlet shift (%):",

        max(r["percent_shift"] for r in A),

    )

    print(

        "Minimum Robin ground-state energy:",

        min(

            r["epsilon"] for r in B

            if r["radial_index"]==0

        ),

    )

    print(

        "Maximum critical parameter difference:",

        max(

            r["critical_relative_difference"]

            for r in C

        ),

    )

    print(

        "Maximum boundary HF error:",

        max(r["scaled_error"] for r in D),

    )

    print(

        "Maximum attractive Robin mesh error:",

        max(

            r["scaled_mesh_error_final"]

            for r in E

        ),

    )

    print(

        "Maximum attractive Robin domain error:",

        max(

            r["scaled_domain_error"]

            for r in E

        ),

    )

    print(

        "Minimum observed convergence order:",

        min(

            r["observed_order_final"]

            for r in E

        ),

    )

    print(

        "Maximum observed convergence order:",

        max(

            r["observed_order_final"]

            for r in E

        ),

    )

    print()

    print("Total checks:",len(CHECKS))

    print("Passed:",sum(CHECKS))

    print("Failed:",len(CHECKS)-sum(CHECKS))

    print(

        "STATUS:",

        "PASS" if all(CHECKS) else "FAIL",

    )

    print("="*90)

    if not all(CHECKS):

        print("FAILED CHECKS:")

        for row in AUDIT:

            if row["status"]=="FAIL":

                print(row["test"])

        raise SystemExit(1)

    plot_spectra(B)

    plot_critical(C)

    plot_profiles(profiles)

    print("E13 FIGURE EXPORT: PASS")

