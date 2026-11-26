#!/usr/bin/env python3
"""
E04 - Schematic representation of DVIS geometry.

Manuscript: Elastic quantum ring
Manuscript ID: axioms-4742896

The helical curves illustrate angular-longitudinal
coupling. They are not an isometric embedding
of the DVIS metric.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import Circle
from matplotlib.patches import Wedge


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
GRAY = "#888888"

BETA = 0.5
RB = abs(BETA)
R_OUT = 1.4
R0 = 1.0
HEIGHT = 5.0

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "mathtext.fontset": "stix",
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# GEOMETRY FUNCTIONS
# ============================================================

def metric(rho, beta):

    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, rho**2, beta],
        [0.0, beta, 1.0],
    ])


def cylinder(ax, radius, color, alpha):

    phi = np.linspace(0, 2*np.pi, 100)
    z = np.linspace(0, HEIGHT, 60)

    phi_grid, z_grid = np.meshgrid(phi, z)

    x = radius*np.cos(phi_grid)
    y = radius*np.sin(phi_grid)

    ax.plot_surface(
        x, y, z_grid,
        color=color,
        alpha=alpha,
        linewidth=0,
        shade=False,
    )


def ring(ax, radius, z, color, **kwargs):

    phi = np.linspace(0, 2*np.pi, 400)

    ax.plot(
        radius*np.cos(phi),
        radius*np.sin(phi),
        np.full_like(phi, z),
        color=color,
        **kwargs,
    )


def configure_3d(ax):

    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_zlim(0, HEIGHT + 0.3)

    ax.set_box_aspect((1, 1, 1.5))

    ax.view_init(elev=19, azim=-55)

    ax.set_axis_off()


# ============================================================
# AUDIT OF THE METRIC
# ============================================================

print("=" * 76)
print("E04 - DVIS GEOMETRY")
print("=" * 76)

checks = []

for rho in [0.25, 0.5, 0.75, 1.0, 1.4]:

    g = metric(rho, BETA)

    det_num = np.linalg.det(g)
    det_exact = rho**2 - BETA**2

    eigenvalues = np.linalg.eigvalsh(g)

    det_check = np.isclose(
        det_num, det_exact,
        atol=1e-12,
    )

    positive_check = (
        np.all(eigenvalues > 1e-12)
        == (rho > RB)
    )

    checks.extend([
        det_check,
        positive_check,
    ])

    print(
        f"rho={rho:.3f} "
        f"det(g)={det_num:+.8f} "
        f"min_eig={eigenvalues.min():+.8f}"
    )

print()

degenerate = np.isclose(
    np.linalg.det(metric(RB, BETA)),
    0.0,
    atol=1e-12,
)

checks.append(degenerate)

print("Boundary degeneracy:", degenerate)

if not all(checks):

    raise RuntimeError("Metric audit failed.")


# ============================================================
# FIGURE
# ============================================================

fig = plt.figure(figsize=(13.5, 5.5))

ax1 = fig.add_subplot(131, projection="3d")
ax2 = fig.add_subplot(132, projection="3d")
ax3 = fig.add_subplot(133)


# ============================================================
# PANEL A: REFERENCE GEOMETRY
# ============================================================

cylinder(ax1, R_OUT, BLUE, 0.07)

z = np.linspace(0, HEIGHT, 200)

for phi in np.linspace(
    0, 2*np.pi, 8, endpoint=False
):

    ax1.plot(
        np.full_like(z, R_OUT*np.cos(phi)),
        np.full_like(z, R_OUT*np.sin(phi)),
        z,
        color=BLUE,
        linewidth=1.2,
        alpha=0.75,
    )

for zi in [0, HEIGHT]:

    ring(
        ax1, R_OUT, zi, BLUE,
        linewidth=1.3,
    )

ax1.quiver(
    0, 0, 0,
    0, 0, HEIGHT + 0.3,
    color="black",
    arrow_length_ratio=0.05,
    linewidth=1.0,
)

ax1.text(
    0, 0, HEIGHT + 0.4,
    r"$z$",
)

ax1.set_title(
    r"(a) Reference geometry, $\beta=0$",
    pad=12,
)

configure_3d(ax1)


# ============================================================
# PANEL B: SCHEMATIC HELICAL COUPLING
# ============================================================

cylinder(ax2, RB, GRAY, 0.35)
cylinder(ax2, R_OUT, BLUE, 0.04)

phi = np.linspace(0, 3*np.pi, 1000)

for phase in np.linspace(
    0, 2*np.pi, 6, endpoint=False
):

    xh = R_OUT*np.cos(phi + phase)
    yh = R_OUT*np.sin(phi + phase)
    zh = BETA*phi

    ax2.plot(
        xh, yh, zh,
        color=BLUE,
        linewidth=1.5,
        alpha=0.85,
    )

for zi in [0, HEIGHT]:

    ring(
        ax2, RB, zi, GRAY,
        linewidth=1.2,
    )

ax2.quiver(
    0, 0, 0,
    0, 0, HEIGHT + 0.3,
    color="black",
    arrow_length_ratio=0.05,
    linewidth=1.0,
)

ax2.text(
    0, 0, HEIGHT + 0.4,
    r"$z$",
)

ax2.set_title(
    "(b) Schematic DVIS coupling",
    pad=12,
)

configure_3d(ax2)


# ============================================================
# PANEL C: RADIAL CROSS-SECTION
# ============================================================

annulus = Wedge(
    (0, 0),
    R_OUT,
    0, 360,
    width=R_OUT-RB,
    facecolor=BLUE,
    alpha=0.09,
    edgecolor="none",
)

ax3.add_patch(annulus)

core = Circle(
    (0, 0),
    RB,
    facecolor="0.85",
    edgecolor="0.45",
    hatch="////",
    linestyle="--",
    linewidth=1.3,
)

ax3.add_patch(core)

outer = Circle(
    (0, 0),
    R_OUT,
    facecolor="none",
    edgecolor=BLUE,
    linestyle=":",
    linewidth=1.5,
)

ax3.add_patch(outer)

minimum = Circle(
    (0, 0),
    R0,
    facecolor="none",
    edgecolor=GREEN,
    linestyle="--",
    linewidth=2.0,
)

ax3.add_patch(minimum)

ax3.annotate(
    "",
    xy=(RB, 0),
    xytext=(0, 0),
    arrowprops={
        "arrowstyle": "<->",
        "color": "black",
    },
)

ax3.text(
    RB/2, 0.10,
    r"$|\beta|$",
    ha="center",
)

theta = np.deg2rad(125)

xr = R0*np.cos(theta)
yr = R0*np.sin(theta)

ax3.annotate(
    "",
    xy=(xr, yr),
    xytext=(0, 0),
    arrowprops={
        "arrowstyle": "->",
        "color": GREEN,
        "linewidth": 1.5,
    },
)

ax3.text(
    xr*0.65-0.16,
    yr*0.65,
    r"$\rho_0$",
    color=GREEN,
    fontsize=12,
)

ax3.text(
    0, -0.24,
    "Excluded\ncore",
    ha="center",
    va="center",
    fontsize=9,
)

ax3.text(
    0, -1.65,
    r"Physical domain: $\rho>|\beta|$",
    ha="center",
    color=BLUE,
    fontsize=11,
)

ax3.annotate(
    "TIP minimum",
    xy=(R0, 0),
    xytext=(0.55, 1.25),
    color=GREEN,
    fontsize=10,
    arrowprops={
        "arrowstyle": "->",
        "color": GREEN,
    },
)

ax3.set_xlim(-1.7, 1.7)
ax3.set_ylim(-1.85, 1.7)

ax3.set_aspect("equal")
ax3.set_axis_off()

ax3.set_title(
    "(c) Radial confinement domain",
    pad=12,
)


# ============================================================
# FINAL LAYOUT
# ============================================================

fig.subplots_adjust(
    left=0.025,
    right=0.98,
    bottom=0.09,
    top=0.84,
    wspace=0.08,
)

fig.suptitle(
    "Geometric setting of the elastic quantum ring",
    fontsize=14,
    y=0.96,
)

fig.text(
    0.5, 0.025,
    "Schematic representation; "
    "not an isometric embedding. "
    "The outer guide is not a physical boundary.",
    ha="center",
    fontsize=9,
    color="0.35",
)

for extension in ["pdf", "png"]:

    path = FIG_DIR / (
        f"fig05_dvis_geometry.{extension}"
    )

    fig.savefig(
        path,
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.15,
    )

    print(path)

plt.close(fig)

print()
print("=" * 76)
print("E04 SUMMARY")
print("=" * 76)
print("Total checks: ", len(checks))
print("Passed:       ", sum(checks))
print("Failed:       ", len(checks)-sum(checks))
print("STATUS: PASS")
print("=" * 76)

