# Elastic Quantum Ring

## Overview

This repository contains the computational framework
developed for the analytical and numerical investigation
of elastic quantum rings in distorted cylindrical
geometry under the Tan-Inkson confinement potential.

The investigation combines exact confluent Heun
polynomial solutions with finite-element spectral
calculations, allowing the analysis of quantum states
without imposing polynomial termination conditions.

## Associated Manuscript

**Elastic quantum ring: Exact solutions,
self-adjoint extensions, and numerical spectra**

Authors:

- R. L. L. Vitória
- F. M. O. Moucherek

Manuscript under revision.

## Scientific Scope

The computational framework investigates:

- Distorted cylindrical geometry.
- Tan-Inkson confinement potential.
- Confluent Heun polynomial solutions.
- General radial eigenvalue problems.
- Finite-element spectral methods.
- Self-adjoint boundary conditions.
- Neumann, Dirichlet and Robin realizations.
- Radial probability distributions.
- Hellmann-Feynman relations.
- Angular-longitudinal coupling.
- Defect-induced energy minima.
- Recovery of the Euclidean limit.

## Repository Structure

| Directory | Description |
|-----------|-------------|
| `src/` | Numerical solvers and computational modules |
| `scripts/` | Scientific experiments and figure generation |
| `tests/` | Computational validation routines |
| `results/tables/` | Numerical results in CSV format |
| `results/figures/` | Scientific figures in PDF format |

## Computational Experiments

| ID | Investigation |
|----|---------------|
| E01 | Tan-Inkson potential |
| E02 | Radial probability distributions |
| E03 | Polynomial scaling relations |
| E04 | Distorted cylindrical geometry |
| E05 | Symbolic verification |
| E06 | First-degree Heun polynomial solutions |
| E07 | Second-degree Heun polynomial solutions |
| E08 | Finite-element spectral solver |
| E09 | Exact analytical benchmarks |
| E10 | Numerical convergence |
| E11 | Fixed-confinement radial spectra |
| E12 | Radial localization |
| E13 | Self-adjoint extensions |
| E13G | Critical-state validation |
| E14 | Fixed physical confinement |
| E15 | Angular-longitudinal coupling |
| E16 | Euclidean limit and energy minima |

## Computational Environment

The computational routines were developed and
executed in a Linux environment using Python.

Validated software versions:

- Python 3.14.10
- NumPy 2.5.4
- SciPy 1.18.1
- Matplotlib 3.11.2
- SymPy 1.14.0

The complete dependency snapshot is provided in
`requirements.txt`.

## Installation

Clone the repository:

```bash
git clone https://github.com/fernando-moucherek/Elastic-Quantum-Ring.git
cd Elastic-Quantum-Ring
```

Create an isolated Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Numerical Reproducibility

The computational methodology includes analytical
benchmarks, symbolic checks, mesh-refinement studies,
domain-convergence tests and independent numerical
validation procedures.

Numerical datasets and scientific figures are provided
to facilitate the inspection and reproduction of the
results presented in the associated manuscript.

## Citation

Please cite the associated scientific manuscript
when using this computational framework.

Bibliographic information will be updated following
publication.

## License

Distribution and reuse conditions will be specified
following agreement between the authors.
