#!/usr/bin/env python3
"""The solvability lemma on a periodic grid, the torus sampled: Fourier modes by the fast Fourier transform, and the
lattice's own Laplacian.

On an N³ grid of side 2π, the spectral Laplacian multiplies each mode k by −|k|², the constant mode by zero, so its
mean is zero for any periodic U; the lattice Laplacian's six neighbours less six times the site sum to zero over the
grid, exactly on integer fields. Solving ∇²U = f mode by mode, with the constant mode set to zero, meets f to rounding
when f's mean is removed, and leaves the residual at minus the mean, everywhere, when it is not; the Laplacian's null
space on the grid is the constant alone, so two solutions differ by a constant.

The second routes of step.solvability.mean and step.solvability.solution, written from the modes alone; their first
routes are the symbolic sums of workings/solvability.py.

Writes workings/out/solvability_grid.json; exits 1 on any failure.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from adm import Checks  # noqa: E402

MEAN = 'step.solvability.mean'
SOLUTION = 'step.solvability.solution'
POINTS = 16
ROUNDING = 1e-11

C = Checks('solvability_grid', HERE.parent)
generator = np.random.default_rng(20261210)

k1 = np.fft.fftfreq(POINTS, d=1.0 / POINTS)
k_squared = sum(k ** 2 for k in np.meshgrid(k1, k1, k1, indexing='ij'))


def smooth_field(mean):
    """A periodic field of the lowest modes, |k| ≤ 3, with random coefficients and the given mean."""
    spectrum = (generator.standard_normal(k_squared.shape) + 1j * generator.standard_normal(k_squared.shape))
    spectrum[k_squared > 9] = 0
    field = np.fft.ifftn(spectrum).real
    return field - field.mean() + mean


def spectral_laplacian(field):
    return np.fft.ifftn(-k_squared * np.fft.fftn(field)).real


def lattice_laplacian(field):
    return sum(np.roll(field, shift, axis) for axis in range(3) for shift in (1, -1)) - 6 * field


def solve(source, constant=0.0):
    """∇²U = source mode by mode, the modes k ≠ 0 divided by −|k|², the constant mode set to the given value."""
    spectrum = np.fft.fftn(source)
    found = np.zeros_like(spectrum)
    moving = k_squared > 0
    found[moving] = -spectrum[moving] / k_squared[moving]
    found[~moving] = constant * source.size
    return np.fft.ifftn(found).real


# ==== the mean =========================================================================================================
fields = [smooth_field(mean) for mean in (0.0, 1.0, -2.5)]
means = [abs(spectral_laplacian(u).mean()) / np.abs(spectral_laplacian(u)).max() for u in fields]
C.check(MEAN, 'spectral', f'on a {POINTS}³ periodic grid the spectral Laplacian of three fields, with means 0, 1 and −2.5, '
        f'has mean zero to rounding, relative to its largest value', max(means) < ROUNDING, route='second',
        detail='; '.join(f'relative mean {m:.1e}' for m in means))
integers = generator.integers(-1000, 1000, size=(POINTS,) * 3)
C.check(MEAN, 'lattice', 'the lattice Laplacian of an integer field sums to exactly zero over the grid', route='second',
        ok=int(lattice_laplacian(integers).sum()) == 0, detail=f'sum {int(lattice_laplacian(integers).sum())}')

# ==== the solution =====================================================================================================
source = smooth_field(0.0)
u = solve(source)
met = np.abs(spectral_laplacian(u) - source).max() / np.abs(source).max()
C.check(SOLUTION, 'solve', 'with f’s mean removed, solving mode by mode meets ∇²U = f to rounding', met < ROUNDING,
        route='second', detail=f'relative residual {met:.1e}')
raised = source + 0.75
left = spectral_laplacian(solve(raised)) - raised
C.check(SOLUTION, 'mean_left', 'with a mean of 0.75 left in f, the residual ∇²U − f stays at −0.75 at every point',
        abs(left.mean() + 0.75) < ROUNDING and left.std() < ROUNDING, route='second',
        detail=f'residual mean {left.mean():.12f}; spread {left.std():.1e}')
other = solve(source, constant=3.7)
difference = other - u
C.check(SOLUTION, 'constant', 'a solution with another constant mode differs from the first by that constant alone, and '
        'one mode of the grid’s, the constant, has |k|² = 0', route='second',
        ok=abs(difference.mean() - 3.7) < ROUNDING and difference.std() < ROUNDING and int((k_squared == 0).sum()) == 1)
small = 4
identity = np.eye(small ** 3).reshape((small ** 3,) + (small,) * 3)
matrix = np.array([lattice_laplacian(column).ravel() for column in identity])
rank = int(np.linalg.matrix_rank(matrix))
C.check(SOLUTION, 'lattice_kernel', f'the lattice Laplacian on a {small}³ grid, as a matrix, has rank one less than its '
        'size, its null space the constant', rank == small ** 3 - 1
        and np.abs(matrix @ np.ones(small ** 3)).max() == 0, route='second', detail=f'rank {rank} of {small ** 3}')

sys.exit(C.finish())
