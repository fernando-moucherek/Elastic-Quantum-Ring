#!/usr/bin/env python3
"""
E05 - Independent symbolic audit.

Manuscript: Elastic quantum ring
Manuscript ID: axioms-4742896

Symbolic verification of the metric, radial equation,
confluent Heun reduction, polynomial recurrence,
boundary conditions and exact solutions.
"""

from pathlib import Path
import csv
import sympy as sp


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
TAB_DIR = ROOT / "results" / "tables"

TAB_DIR.mkdir(parents=True, exist_ok=True)

RESULTS = []

rho, b, m, w, q, s = sp.symbols(
    "rho b m w q s", positive=True
)

beta, gamma, k, l = sp.symbols(
    "beta gamma k l", real=True
)

phi, z, t = sp.symbols(
    "phi z t", real=True
)

A, E, mu, nu = sp.symbols(
    "A E mu nu", real=True
)

delta, eta = sp.symbols(
    "delta eta", nonnegative=True
)

xi = sp.symbols("xi", positive=True)

n, j = sp.symbols(
    "n j", integer=True, nonnegative=True
)

# A represents the spectral parameter alpha^2.
# b represents the positive inner radius |beta|.
# D = 2*s - 1.
D = 2*s - 1


def simplify(expr):

    return sp.simplify(
        sp.factor(
            sp.together(expr)
        )
    )


def check(name, calculated, expected=0):

    if isinstance(calculated, sp.MatrixBase):

        residual = (
            calculated - expected
        ).applyfunc(simplify)

        passed = all(
            value == 0 for value in residual
        )

    else:

        residual = simplify(
            calculated - expected
        )

        passed = residual == 0

    RESULTS.append({
        "test": name,
        "status": "PASS" if passed else "FAIL",
        "residual": str(residual),
    })

    status = "PASS" if passed else "FAIL"

    print(f"{name:58s}: {status}")

    if not passed:
        print("    Residual:", residual)

    return passed


def section(title):

    print()
    print("-" * 76)
    print(title)
    print("-" * 76)


print("=" * 76)
print("E05 - SYMBOLIC AUDIT")
print("=" * 76)
print("SymPy version:", sp.__version__)


# ============================================================
# E05.01 - METRIC AND INVERSE
# ============================================================

section("E05.01 - METRIC AND INVERSE")

g = sp.Matrix([
    [1, 0, 0],
    [0, rho**2, beta],
    [0, beta, 1],
])

g_inv = g.inv()

g_inv_expected = sp.Matrix([
    [1, 0, 0],
    [
        0,
        1/(rho**2-beta**2),
        -beta/(rho**2-beta**2),
    ],
    [
        0,
        -beta/(rho**2-beta**2),
        rho**2/(rho**2-beta**2),
    ],
])

check(
    "Inverse metric",
    g_inv,
    g_inv_expected,
)

check(
    "Metric times inverse",
    g*g_inv,
    sp.eye(3),
)

dr, dp, dz = sp.symbols("dr dp dz", real=True)

dX = sp.Matrix([dr, dp, dz])

line_element = (dX.T*g*dX)[0]

check(
    "Equivalent line element decomposition",
    line_element,
    dr**2
    + (rho**2-beta**2)*dp**2
    + (dz+beta*dp)**2,
)


# ============================================================
# E05.02 - DETERMINANT AND DOMAIN
# ============================================================

section("E05.02 - DETERMINANT AND DOMAIN")

det_g = g.det()

check(
    "Metric determinant",
    det_g,
    rho**2-beta**2,
)

check(
    "Degeneracy at rho=|beta|",
    det_g.subs(rho**2, beta**2),
    0,
)

check(
    "First leading principal minor",
    g[:1, :1].det(),
    1,
)

check(
    "Second leading principal minor",
    g[:2, :2].det(),
    rho**2,
)


# ============================================================
# E05.03 - LAPLACE-BELTRAMI OPERATOR
# ============================================================

section("E05.03 - LAPLACE-BELTRAMI OPERATOR")

coords = (rho, phi, z)

F = sp.Function("F")(*coords)

weight = sp.sqrt(det_g)

LB = sum(
    sp.diff(
        weight*g_inv[a, c]
        * sp.diff(F, coords[c]),
        coords[a],
    )
    for a in range(3)
    for c in range(3)
) / weight

LB_expected = (
    sp.diff(F, rho, 2)
    + rho/(rho**2-beta**2)
    * sp.diff(F, rho)
    + (
        sp.diff(F, phi, 2)
        - 2*beta*sp.diff(F, phi, z)
        + beta**2*sp.diff(F, z, 2)
    )/(rho**2-beta**2)
    + sp.diff(F, z, 2)
)

check(
    "Independent Laplace-Beltrami derivation",
    LB,
    LB_expected,
)


# ============================================================
# E05.04 - SEPARATION OF VARIABLES
# ============================================================

section("E05.04 - RADIAL SCHRODINGER EQUATION")

R = sp.Function("R")(rho)

phase = sp.exp(
    sp.I*l*phi + sp.I*k*z
)

Psi = phase*R

LB_sep = sp.diff(Psi, rho, 2)

LB_sep += (
    rho/(rho**2-beta**2)
    * sp.diff(Psi, rho)
)

LB_sep += (
    sp.diff(Psi, phi, 2)
    - 2*beta*sp.diff(Psi, phi, z)
    + beta**2*sp.diff(Psi, z, 2)
)/(rho**2-beta**2)

LB_sep += sp.diff(Psi, z, 2)

LB_radial = simplify(LB_sep/phase)

radial_expected = (
    sp.diff(R, rho, 2)
    + rho/(rho**2-beta**2)*sp.diff(R, rho)
    - (l-k*beta)**2/(rho**2-beta**2)*R
    - k**2*R
)

check(
    "Separated kinetic operator",
    LB_radial,
    radial_expected,
)

check(
    "Angular-longitudinal coupling",
    (
        sp.diff(Psi, phi)
        - beta*sp.diff(Psi, z)
    )/phase,
    sp.I*(l-k*beta)*R,
)

a1 = sp.symbols("a1", nonnegative=True)
a2 = sp.symbols("a2", positive=True)

V = (
    a1/rho**2
    + a2*rho**2
    - 2*sp.sqrt(a1*a2)
)

schrodinger_radial = (
    LB_radial + 2*m*(E-V)*R
)

eq06_expected = (
    sp.diff(R, rho, 2)
    + rho/(rho**2-beta**2)*sp.diff(R, rho)
    - (l-k*beta)**2/(rho**2-beta**2)*R
    - 2*m*a1/rho**2*R
    - 2*m*a2*rho**2*R
    + (
        2*m*E-k**2+4*m*sp.sqrt(a1*a2)
    )*R
)

check(
    "Radial Schrodinger equation (Eq. 6)",
    schrodinger_radial,
    eq06_expected,
)


# ============================================================
# E05.05 - RADIAL ANSATZ
# ============================================================

section("E05.05 - RADIAL ANSATZ")

f = sp.Function("f")(rho)

prefactor = (
    rho**s * sp.exp(-w*rho**2/2)
)

R_ansatz = prefactor*f

radial_eq = (
    sp.diff(R_ansatz, rho, 2)
    + rho/(rho**2-b**2)
    * sp.diff(R_ansatz, rho)
    - gamma**2/(rho**2-b**2)*R_ansatz
    - s*(s-1)/rho**2*R_ansatz
    - w**2*rho**2*R_ansatz
    + A*R_ansatz
)

transformed = simplify(
    radial_eq/prefactor
)

P_rho = (
    -2*w*rho
    + 2*s/rho
    + rho/(rho**2-b**2)
)

Q_rho = (
    (s-gamma**2-w*b**2)/(rho**2-b**2)
    + A-w*(2*s+2)
)

eq09_expected = (
    sp.diff(f, rho, 2)
    + P_rho*sp.diff(f, rho)
    + Q_rho*f
)

check(
    "Transformed radial equation (Eq. 9)",
    transformed,
    eq09_expected,
)


# ============================================================
# E05.06 - HEUN COORDINATE
# ============================================================

section("E05.06 - HEUN COORDINATE TRANSFORMATION")

h = sp.Function("h")(xi)

h_rho = sp.Function("h")(rho**2/b**2)

check(
    "First derivative transformation",
    sp.diff(h_rho, rho),
    2*rho/b**2
    * sp.Subs(sp.diff(h, xi), xi, rho**2/b**2),
)

check(
    "Second derivative transformation",
    sp.diff(h_rho, rho, 2),
    (
        4*rho**2/b**4
        * sp.Subs(
            sp.diff(h, xi, 2),
            xi,
            rho**2/b**2,
        )
        + 2/b**2
        * sp.Subs(
            sp.diff(h, xi),
            xi,
            rho**2/b**2,
        )
    ),
)

P_xi = simplify(
    (
        2/b**2
        + P_rho*2*rho/b**2
    )/(4*rho**2/b**4)
).subs(
    rho, b*sp.sqrt(xi)
).subs(
    w, q/b**2
)

Q_xi = simplify(
    Q_rho/(4*rho**2/b**4)
).subs(
    rho, b*sp.sqrt(xi)
).subs(
    w, q/b**2
)

P_heun = (
    -q
    + (2+D)/(2*xi)
    + 1/(2*(xi-1))
)

check(
    "Heun first derivative coefficient",
    P_xi,
    P_heun,
)


# ============================================================
# E05.07 - HEUN COEFFICIENTS
# ============================================================

section("E05.07 - HEUN COEFFICIENTS")

mu_exact = (
    A*b**2/4
    + gamma**2/4
    - q/2
    - q*D/4
    - (1+D)/8
)

nu_exact = (
    (1+D)/8
    - gamma**2/4
    - q/4
)

Q_heun = (
    mu_exact/xi
    + nu_exact/(xi-1)
)

check(
    "Heun zeroth derivative coefficient",
    Q_xi,
    Q_heun,
)

mu_derived = sp.limit(
    xi*Q_xi,
    xi, 0,
)

nu_derived = sp.limit(
    (xi-1)*Q_xi,
    xi, 1,
)

check(
    "Heun coefficient mu (Eq. 11)",
    mu_derived,
    mu_exact,
)

check(
    "Heun coefficient nu (Eq. 12)",
    nu_derived,
    nu_exact,
)

check(
    "Sum of Heun coefficients",
    mu_exact+nu_exact,
    (A*b**2-q*(D+3))/4,
)


# ============================================================
# E05.08 - STANDARD HEUN PARAMETERS
# ============================================================

section("E05.08 - STANDARD HEUN PARAMETERS")

# Standard five-parameter HeunC convention:
# HeunC(ah, bh, ch, dh, eh; xi)
#
# mu = (ah-bh-ch+ah*bh-bh*ch)/2 - eh
# nu = (ah+bh+ch+ah*ch+bh*ch)/2 + dh + eh

ah = -q
bh = D/2
ch = -sp.Rational(1, 2)
dh = A*b**2/4

eh = (
    -A*b**2/4
    -gamma**2/4
    +sp.Rational(3, 8)
)

mu_standard = (
    ah-bh-ch+ah*bh-bh*ch
)/2-eh

nu_standard = (
    ah+bh+ch+ah*ch+bh*ch
)/2+dh+eh

check(
    "HeunC convention: mu",
    mu_standard,
    mu_exact,
)

check(
    "HeunC convention: nu",
    nu_standard,
    nu_exact,
)

check(
    "HeunC convention: first derivative",
    ah+(bh+1)/xi+(ch+1)/(xi-1),
    P_heun,
)


# ============================================================
# E05.09 - FROBENIUS RECURRENCE
# ============================================================

section("E05.09 - FROBENIUS RECURRENCE")

g_coeff = sp.symbols("g0:9")

series = sum(
    g_coeff[r]*xi**r
    for r in range(9)
)

# Equation multiplied by 2*xi*(xi-1).

series_eq = sp.expand(
    2*xi*(xi-1)*sp.diff(series, xi, 2)
    + (
        -2*q*xi*(xi-1)
        + (2+D)*(xi-1)
        + xi
    )*sp.diff(series, xi)
    + (
        2*mu*(xi-1)
        + 2*nu*xi
    )*series
)

coefficient_zero = series_eq.coeff(xi, 0)

g1_derived = sp.solve(
    coefficient_zero,
    g_coeff[1],
)[0]

check(
    "Initial Frobenius coefficient (Eq. 16)",
    g1_derived,
    -2*mu*g_coeff[0]/(2+D),
)

# Independently verify the recurrence for j=0,...,6.

for jj in range(7):

    coefficient = series_eq.coeff(
        xi, jj+1
    )

    derived = sp.solve(
        coefficient,
        g_coeff[jj+2],
    )[0]

    expected = (
        (
            (jj+1)
            *(2*jj+3+D+2*q)
            -2*mu
        )*g_coeff[jj+1]
        +2*(mu+nu-q*jj)*g_coeff[jj]
    )/(
        (jj+2)*(2*jj+4+D)
    )

    check(
        f"Frobenius recurrence j={jj} (Eq. 15)",
        derived,
        expected,
    )


# General recurrence from the action on
# three contributing monomials.

C0 = 2*(mu+nu-q*j)

C1 = (
    (j+1)*(2*j+3+D+2*q)-2*mu
)

C2 = -(j+2)*(2*j+4+D)

# Contributions to the coefficient of xi^(j+1):
# xi^j, xi^(j+1), xi^(j+2).

def monomial_operator(power):

    return (
        2*xi*(xi-1)
        * power*(power-1)*xi**(power-2)
        + (
            -2*q*xi*(xi-1)
            +(2+D)*(xi-1)+xi
        )*power*xi**(power-1)
        +(
            2*mu*(xi-1)+2*nu*xi
        )*xi**power
    )

# Divide by xi^(j+1), then extract
# the coefficient independent of xi.

def coefficient_of_target(power):

    expr = sp.expand(
        sp.powsimp(
            monomial_operator(power)
            /xi**(j+1),
            force=True,
        )
    )

    expr = sp.expand(
        sp.powsimp(expr, force=True)
    )

    return expr.coeff(xi, 0)


check(
    "General recurrence: coefficient of g_j",
    coefficient_of_target(j),
    C0,
)

check(
    "General recurrence: coefficient of g_(j+1)",
    coefficient_of_target(j+1),
    C1,
)

check(
    "General recurrence: coefficient of g_(j+2)",
    coefficient_of_target(j+2),
    C2,
)


# ============================================================
# E05.10 - POLYNOMIAL TERMINATION
# ============================================================

section("E05.10 - POLYNOMIAL TERMINATION")

# The highest power of the multiplied Heun equation
# for a degree-n polynomial is proportional to
# 2*(mu+nu-q*n).

highest = (
    2*(mu+nu-q*n)
)

check(
    "Highest-degree coefficient vanishes",
    highest.subs(nu, q*n-mu),
    0,
)

A_term = sp.solve(
    mu_exact+nu_exact-q*n,
    A,
)[0]

check(
    "Spectral termination condition",
    A_term,
    q*(4*n+D+3)/b**2,
)

check(
    "Termination condition in rho variables",
    A_term.subs(q, w*b**2),
    w*(4*n+D+3),
)


# ============================================================
# E05.11 - CONSTANT POLYNOMIAL
# ============================================================

section("E05.11 - CONSTANT POLYNOMIAL SOLUTION")

q0 = sp.solve(nu_exact, q)[0]

check(
    "Constant-polynomial tuning q=s-gamma^2",
    q0,
    s-gamma**2,
)

A0 = simplify(
    A_term.subs(n, 0).subs(q, q0)
)

check(
    "Constant-polynomial spectral parameter",
    A0,
    (s-gamma**2)*(D+3)/b**2,
)

check(
    "Constant-polynomial mu=0",
    mu_exact.subs({
        q: q0,
        A: A0,
    }),
    0,
)

check(
    "Constant-polynomial nu=0",
    nu_exact.subs(q, q0),
    0,
)

R0 = rho**s*sp.exp(
    -(s-gamma**2)*rho**2/(2*b**2)
)

w0 = q0/b**2

residual_R0 = (
    sp.diff(R0, rho, 2)
    + rho/(rho**2-b**2)*sp.diff(R0, rho)
    - gamma**2/(rho**2-b**2)*R0
    - s*(s-1)/rho**2*R0
    - w0**2*rho**2*R0
    + A0*R0
)

check(
    "Exact radial eigenfunction residual",
    residual_R0/R0,
    0,
)

check(
    "Selected confinement strength (Eq. 21)",
    q0**2/(2*m*b**4),
    (
        s+s*(s-1)-2*s*gamma**2+gamma**4
    )/(2*m*b**4),
)


# ============================================================
# E05.12 - INNER BOUNDARY
# ============================================================

section("E05.12 - INNER BOUNDARY CONDITION")

weighted_flux = (
    sp.sqrt(rho**2-b**2)
    *sp.diff(R0, rho)
)

check(
    "Exact solution weighted boundary derivative",
    sp.limit(weighted_flux, rho, b, dir="+"),
    0,
)

check(
    "Boundary amplitude is finite",
    sp.limit(R0, rho, b, dir="+"),
    b**s*sp.exp(
        -(s-gamma**2)/2
    ),
)

# The regular branch obeys R'(b)/R(b)=gamma^2/b.

check(
    "Regular-branch logarithmic derivative",
    simplify(
        sp.diff(R0, rho)/R0
    ).subs(rho, b),
    gamma**2/b,
)


# ============================================================
# E05.13 - FROBENIUS AT THE INNER BOUNDARY
# ============================================================

section("E05.13 - INNER ENDPOINT FROBENIUS")

e = sp.symbols("e", positive=True)

p = sp.symbols("p", real=True)

# Leading equation:
# R'' + R'/(2e) - gamma^2*R/(2b*e) + ... = 0

test_power = e**p

leading_derivatives = (
    sp.diff(test_power, e, 2)
    +sp.diff(test_power, e)/(2*e)
)

indicial = simplify(
    leading_derivatives/e**(p-2)
)

check(
    "Inner endpoint indicial polynomial",
    indicial,
    p*(p-sp.Rational(1, 2)),
)

check(
    "Regular Frobenius exponent p=0",
    indicial.subs(p, 0),
    0,
)

check(
    "Second Frobenius exponent p=1/2",
    indicial.subs(
        p, sp.Rational(1, 2)
    ),
    0,
)

C = sp.symbols("C", real=True)

regular_trial = 1+C*e

regular_residual = (
    sp.diff(regular_trial, e, 2)
    + (b+e)/((b+e)**2-b**2)
    *sp.diff(regular_trial, e)
    - gamma**2/((b+e)**2-b**2)
    *regular_trial
)

regular_coefficient = sp.limit(
    e*regular_residual,
    e, 0, dir="+",
)

C_exact = sp.solve(
    regular_coefficient, C
)[0]

check(
    "Regular branch first-order coefficient",
    C_exact,
    gamma**2/b,
)

B = sp.symbols("B", real=True)

branch2 = B*sp.sqrt(e)

check(
    "Second-branch weighted endpoint derivative",
    sp.limit(
        sp.sqrt((b+e)**2-b**2)
        *sp.diff(branch2, e),
        e, 0, dir="+",
    ),
    B*sp.sqrt(2*b)/2,
)


# ============================================================
# E05.14 - ENERGY EXPRESSIONS
# ============================================================

section("E05.14 - EXACT ENERGY EXPRESSIONS")

# For the admissible constant-polynomial family,
# q > 0 and q = s-gamma^2.

energy_reduced = (
    k**2/(2*m)
    + q/(2*m*b**2)
    *(D+3-2*sp.sqrt(delta))
)

energy_expected = (
    k**2/(2*m)
    +(s-gamma**2)/(2*m*b**2)
    *(D+3-2*sp.sqrt(delta))
)

check(
    "General constant-polynomial energy (Eq. 22)",
    energy_reduced.subs(q, q0),
    energy_expected,
)

a2_zero = s**2/(2*m*b**4)

check(
    "Confinement parameter k=l=0 (Eq. 23)",
    a2_zero,
    (1+D)**2/(8*m*b**4),
)

energy24 = (
    -s*sp.sqrt(delta)/(m*b**2)
    +(1+D)/(4*m*b**2)
    +(D+2)*s/(2*m*b**2)
)

energy25 = (
    s/(2*m*b**2)
    *(D+3-2*sp.sqrt(delta))
)

check(
    "Equivalence of Eqs. (24) and (25)",
    energy24,
    energy25,
)

check(
    "Energy scaling derivative",
    b*sp.diff(energy25, b),
    -2*energy25,
)

check(
    "Confinement scaling derivative",
    b*sp.diff(a2_zero, b),
    -4*a2_zero,
)


# ============================================================
# E05.15 - PARABOLIC LIMIT
# ============================================================

section("E05.15 - PARABOLIC LIMIT")

check(
    "Parabolic energy (Eq. 26)",
    energy25.subs({
        delta: 0,
        s: 1,
    }),
    2/(m*b**2),
)

check(
    "Parabolic confinement",
    a2_zero.subs(s, 1),
    1/(2*m*b**4),
)

check(
    "Parabolic radial profile",
    R0.subs({
        s: 1,
        gamma: 0,
    }),
    rho*sp.exp(-rho**2/(2*b**2)),
)


# ============================================================
# E05.16 - RADIAL PROBABILITY MAXIMUM
# ============================================================

section("E05.16 - RADIAL PROBABILITY MAXIMUM")

x = sp.symbols("x", positive=True)

logP = (
    sp.log(x**2-1)/2
    +2*s*sp.log(x)
    -s*x**2
)

log_derivative = sp.diff(logP, x)

check(
    "Logarithmic probability derivative",
    log_derivative,
    x/(x**2-1)+2*s/x-2*s*x,
)

check(
    "Stationary probability polynomial",
    log_derivative*x*(x**2-1),
    x**2-2*s*(x**2-1)**2,
)

check(
    "Second logarithmic derivative",
    sp.diff(logP, x, 2),
    -(x**2+1)/(x**2-1)**2
    -2*s/x**2-2*s,
)

y_peak = (
    4*s+1+sp.sqrt(8*s+1)
)/(4*s)

check(
    "Exact probability maximum",
    y_peak-2*s*(y_peak-1)**2,
    0,
)

x_peak = sp.sqrt(y_peak)

# Large-s asymptotic behavior.
# Let u=1/sqrt(s), so u approaches zero.

u = sp.symbols("u", positive=True)

asymptotic_peak = x_peak.subs(
    s, 1/u**2
)

check(
    "Large-s asymptotic coefficient",
    sp.limit(
        (asymptotic_peak-1)/u,
        u, 0, dir="+",
    ),
    1/sp.sqrt(8),
)


# ============================================================
# EXPORT AND SUMMARY
# ============================================================

csv_file = TAB_DIR / "E05_symbolic_audit.csv"

with csv_file.open("w", newline="") as handle:

    writer = csv.DictWriter(
        handle,
        fieldnames=[
            "test",
            "status",
            "residual",
        ],
    )

    writer.writeheader()
    writer.writerows(RESULTS)

passed = sum(
    row["status"] == "PASS"
    for row in RESULTS
)

failed = len(RESULTS)-passed

print()
print("=" * 76)
print("E05 SUMMARY")
print("=" * 76)
print("Total checks: ", len(RESULTS))
print("Passed:       ", passed)
print("Failed:       ", failed)
print("CSV output:   ", csv_file)

if failed == 0:
    print("STATUS: PASS")
else:
    print("STATUS: FAIL")

print("=" * 76)

if failed:
    print()
    print("FAILED TESTS:")

    for row in RESULTS:

        if row["status"] == "FAIL":

            print(row["test"])
            print("Residual:", row["residual"])

    raise SystemExit(1)

