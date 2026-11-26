#!/usr/bin/env python3
"""
Finite-element radial spectral solver.

Project: Elastic Quantum Ring
Manuscript: axioms-4742896

Coordinate regularization:
    x = cosh(u)

Generalized eigenvalue problem:
    K c = epsilon M c
"""

from dataclasses import dataclass

import numpy as np

from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
from numpy.polynomial.legendre import leggauss


@dataclass
class SpectralResult:

    u: np.ndarray
    x: np.ndarray

    energies: np.ndarray
    wavefunctions: np.ndarray

    residuals: np.ndarray
    orthogonality_error: float

    delta: float
    q: float
    gamma_squared: float

    boundary: str
    robin_lambda: float

    n_elements: int
    x_max: float


# ============================================================
# 1. TAN-INKSON POTENTIAL
# ============================================================

def tan_inkson(x, delta, q):

    return (
        np.sqrt(delta)/x-q*x
    )**2


# ============================================================
# 2. MATRIX ASSEMBLY
# ============================================================

def assemble_matrices(
    delta,
    q,
    gamma_squared=0.0,
    n_elements=2000,
    x_max=12.0,
    boundary="neumann",
    robin_lambda=0.0,
    quadrature_order=6,
):

    if delta < 0:
        raise ValueError("delta must be nonnegative")

    if q <= 0:
        raise ValueError("q must be positive")

    if gamma_squared < 0:
        raise ValueError(
            "gamma_squared must be nonnegative"
        )

    if x_max <= 1:
        raise ValueError("x_max must exceed 1")

    if n_elements < 10:
        raise ValueError("Insufficient elements")

    boundary = boundary.lower()

    if boundary not in [
        "neumann", "dirichlet", "robin"
    ]:
        raise ValueError(
            "Unknown boundary condition"
        )

    u_max = np.arccosh(x_max)

    u = np.linspace(
        0.0,
        u_max,
        n_elements+1,
    )

    h = u[1]-u[0]

    # Gauss-Legendre quadrature on [-1,1].

    points, weights = leggauss(
        quadrature_order
    )

    N0 = (1-points)/2
    N1 = (1+points)/2

    # Quadrature coordinates in every element.

    centers = (
        u[:-1]+u[1:]
    )/2

    uq = (
        centers[:, None]
        +h*points[None, :]/2
    )

    xq = np.cosh(uq)

    weight_q = np.sinh(uq)**2

    potential_q = (
        gamma_squared
        +weight_q*tan_inkson(
            xq, delta, q
        )
    )

    jacobian = h/2

    # Local mass matrices.

    m00 = jacobian*np.sum(
        weight_q
        *weights[None, :]
        *N0[None, :]**2,
        axis=1,
    )

    m01 = jacobian*np.sum(
        weight_q
        *weights[None, :]
        *N0[None, :]
        *N1[None, :],
        axis=1,
    )

    m11 = jacobian*np.sum(
        weight_q
        *weights[None, :]
        *N1[None, :]**2,
        axis=1,
    )

    # Local stiffness matrices.

    k00 = (
        1/h
        +jacobian*np.sum(
            potential_q
            *weights[None, :]
            *N0[None, :]**2,
            axis=1,
        )
    )

    k01 = (
        -1/h
        +jacobian*np.sum(
            potential_q
            *weights[None, :]
            *N0[None, :]
            *N1[None, :],
            axis=1,
        )
    )

    k11 = (
        1/h
        +jacobian*np.sum(
            potential_q
            *weights[None, :]
            *N1[None, :]**2,
            axis=1,
        )
    )

    # Global tridiagonal matrices.

    M_diag = np.zeros(n_elements+1)
    K_diag = np.zeros(n_elements+1)

    M_diag[:-1] += m00
    M_diag[1:] += m11

    K_diag[:-1] += k00
    K_diag[1:] += k11

    if boundary == "robin":

        K_diag[0] += robin_lambda

    M = diags(
        [m01, M_diag, m01],
        offsets=[-1, 0, 1],
        format="csc",
    )

    K = diags(
        [k01, K_diag, k01],
        offsets=[-1, 0, 1],
        format="csc",
    )

    # Always impose the outer Dirichlet
    # truncation R(u_max)=0.

    if boundary == "dirichlet":

        free = np.arange(
            1, n_elements
        )

    else:

        free = np.arange(
            0, n_elements
        )

    K = K[free, :][:, free].tocsc()
    M = M[free, :][:, free].tocsc()

    return u, K, M, free


# ============================================================
# 3. GENERALIZED EIGENVALUE SOLVER
# ============================================================

def solve_spectrum(
    delta,
    q,
    gamma_squared=0.0,
    n_states=5,
    n_elements=2000,
    x_max=12.0,
    boundary="neumann",
    robin_lambda=0.0,
    quadrature_order=6,
    tol=1e-10,
):

    u, K, M, free = assemble_matrices(
        delta=delta,
        q=q,
        gamma_squared=gamma_squared,
        n_elements=n_elements,
        x_max=x_max,
        boundary=boundary,
        robin_lambda=robin_lambda,
        quadrature_order=quadrature_order,
    )

    if n_states >= K.shape[0]:

        raise ValueError(
            "Too many requested eigenstates"
        )

    # Neumann, Dirichlet and nonnegative Robin:
    # the quadratic form is nonnegative.
    #
    # Negative Robin may support negative energies.
    # Use smallest algebraic eigenvalues in that case.

    if (
        boundary.lower() == "robin"
        and robin_lambda < 0
    ):

        energies, vectors = eigsh(
            K,
            k=n_states,
            M=M,
            which="SA",
            tol=tol,
            maxiter=100000,
        )

    else:

        energies, vectors = eigsh(
            K,
            k=n_states,
            M=M,
            sigma=0.0,
            which="LM",
            tol=tol,
        )

    order = np.argsort(energies)

    energies = energies[order]
    vectors = vectors[:, order]

    residuals = []

    # Explicit weighted normalization.

    for i in range(n_states):

        v = vectors[:, i]

        norm = np.sqrt(v @ (M @ v))

        v = v/norm

        # Fix an arbitrary global phase.

        dominant = np.argmax(np.abs(v))

        if v[dominant] < 0:

            v = -v

        vectors[:, i] = v

        Kv = K @ v
        Mv = M @ v

        residual = np.linalg.norm(
            Kv-energies[i]*Mv
        )

        scale = (
            np.linalg.norm(Kv)
            +abs(energies[i])
            *np.linalg.norm(Mv)
            +1e-30
        )

        residuals.append(
            residual/scale
        )

    gram = vectors.T @ (M @ vectors)

    orthogonality_error = np.max(
        np.abs(
            gram-np.eye(n_states)
        )
    )

    wavefunctions = np.zeros(
        (n_states, len(u))
    )

    wavefunctions[:, free] = vectors.T

    return SpectralResult(

        u=u,
        x=np.cosh(u),

        energies=energies,

        wavefunctions=wavefunctions,

        residuals=np.array(residuals),

        orthogonality_error=float(
            orthogonality_error
        ),

        delta=delta,
        q=q,
        gamma_squared=gamma_squared,

        boundary=boundary,
        robin_lambda=robin_lambda,

        n_elements=n_elements,
        x_max=x_max,
    )


# ============================================================
# 4. PHYSICAL OBSERVABLES
# ============================================================

def probability_density(result, state):

    R = result.wavefunctions[state]

    return np.sinh(result.u)*R**2


def count_nodes(result, state, threshold=1e-7):

    R = result.wavefunctions[state]

    cutoff = threshold*np.max(
        np.abs(R)
    )

    significant = R[
        np.abs(R) > cutoff
    ]

    if len(significant) < 2:
        return 0

    signs = np.sign(significant)

    return int(
        np.sum(
            signs[1:]*signs[:-1] < 0
        )
    )


def dimensional_energy(
    epsilon, mass, beta, k=0.0
):

    if mass <= 0:
        raise ValueError("mass must be positive")

    if beta == 0:
        raise ValueError(
            "beta=0 requires a separate formulation"
        )

    return (
        k*k/(2*mass)
        +epsilon/(2*mass*beta*beta)
    )
