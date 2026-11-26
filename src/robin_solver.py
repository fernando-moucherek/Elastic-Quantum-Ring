#!/usr/bin/env python3
"""
Robust spectral solver for self-adjoint
radial boundary conditions.

Project: Elastic Quantum Ring
Experiment: E13
"""

import numpy as np

from scipy.sparse.linalg import (
    eigsh,
    spsolve,
)

from src.spectral_solver import (
    assemble_matrices,
    SpectralResult,
)


# ============================================================
# POSITIVE DEFINITENESS OF TRIDIAGONAL MATRIX
# ============================================================

def positive_definite_tridiagonal(A):

    diagonal = A.diagonal().copy()

    offdiag = A.diagonal(1)

    pivot = diagonal[0]

    if not np.isfinite(pivot) or pivot <= 0:
        return False

    for i in range(1, len(diagonal)):

        pivot = (
            diagonal[i]
            -offdiag[i-1]**2/pivot
        )

        if not np.isfinite(pivot) or pivot <= 0:

            return False

    return True


# ============================================================
# SAFE SHIFT BELOW THE LOWEST EIGENVALUE
# ============================================================

def safe_spectral_shift(K, M):

    # Start below zero even for positive K.
    # Avoid factorizing a nearly singular K
    # at the critical Robin parameter.

    shift = -1.0

    for _ in range(60):

        A = K-shift*M

        if positive_definite_tridiagonal(A):

            return shift

        shift *= 2.0

    raise RuntimeError(
        "Could not bracket the lowest eigenvalue."
    )


# ============================================================
# ROBUST GENERALIZED SPECTRAL SOLVER
# ============================================================

def solve_boundary_spectrum(

    delta,
    q,
    gamma_squared=0.0,
    boundary="neumann",
    robin_lambda=0.0,
    n_states=5,
    n_elements=4800,
    x_max=12.0,
    quadrature_order=8,
    tol=1e-11,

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

    shift = safe_spectral_shift(K, M)

    energies, vectors = eigsh(

        K,

        k=n_states,

        M=M,

        sigma=shift,

        which="LM",

        tol=tol,

        maxiter=30000,

    )

    order = np.argsort(energies)

    energies = energies[order]

    vectors = vectors[:, order]

    residuals = []

    K_norm = float(
        np.max(
            np.asarray(
                abs(K).sum(axis=1)
            ).ravel()
        )
    )

    M_norm = float(
        np.max(
            np.asarray(
                abs(M).sum(axis=1)
            ).ravel()
        )
    )

    for nr in range(n_states):

        v = vectors[:, nr]

        v /= np.sqrt(v @ (M @ v))

        index = np.argmax(abs(v))

        if v[index] < 0:

            v = -v

        vectors[:, nr] = v

        Kv = K @ v

        Mv = M @ v

        residual = np.linalg.norm(

            Kv-energies[nr]*Mv

        )

        # Normwise backward-error indicator.
        # Well-defined even when epsilon is zero.

        scale = (

            K_norm

            +abs(energies[nr])*M_norm

        )*np.linalg.norm(v)

        scale = max(
            scale,
            np.finfo(float).tiny,
        )

        residuals.append(

            residual/scale

        )

    gram = vectors.T @ (M @ vectors)

    orthogonality = np.max(

        abs(gram-np.eye(n_states))

    )

    wavefunctions = np.zeros(

        (n_states, len(u))

    )

    wavefunctions[:, free] = vectors.T

    result = SpectralResult(

        u=u,

        x=np.cosh(u),

        energies=energies,

        wavefunctions=wavefunctions,

        residuals=np.asarray(residuals),

        orthogonality_error=float(
            orthogonality
        ),

        delta=delta,

        q=q,

        gamma_squared=gamma_squared,

        boundary=boundary,

        robin_lambda=robin_lambda,

        n_elements=n_elements,

        x_max=x_max,

    )

    return result, shift


# ============================================================
# CRITICAL ROBIN PARAMETER
# ============================================================

def critical_robin_parameter(

    delta,
    q,
    gamma_squared=0.0,
    n_elements=4800,
    x_max=12.0,

):

    _, K, M, free = assemble_matrices(

        delta=delta,

        q=q,

        gamma_squared=gamma_squared,

        n_elements=n_elements,

        x_max=x_max,

        boundary="neumann",

        quadrature_order=8,

    )

    e0 = np.zeros(K.shape[0])

    e0[0] = 1.0

    solution = spsolve(K, e0)

    response = solution[0]

    if response <= 0:

        raise RuntimeError(
            "Invalid boundary response."
        )

    lambda_critical = -1.0/response

    return float(lambda_critical)

