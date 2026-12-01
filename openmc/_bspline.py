"""Private B-spline basis helper shared by the B-spline tally filters."""

from numbers import Integral, Real

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import solve


class BSplineBasis:
    r"""B-spline basis on user-specified breakpoints.

    The basis matches the convention used by OpenMC's C++ B-spline filters.
    Given breakpoints :math:`t_0 < \dots < t_m`, degree :math:`p` and length
    :math:`L = t_m - t_0`, the extended knot vector contains the breakpoints
    in the middle. For a clamped basis, :math:`t_0` and :math:`t_m` are
    repeated :math:`p` extra times at each end. For a periodic basis,
    :math:`t_{m-j} - L` is placed before and :math:`t_j + L` after, for
    :math:`j = 1, \dots, p`. Function :math:`i` is the B-spline element on
    knots ``ext[i:i + p + 2]``. There are :math:`m + p` functions when
    clamped, and :math:`m` when periodic (functions :math:`i` and
    :math:`i + m` are summed and the coordinate wraps into
    :math:`[t_0, t_m)`).

    Parameters
    ----------
    degree : int
        Spline degree :math:`p \ge 0`
    knots : sequence of float
        Strictly increasing breakpoints (at least two)
    periodic : bool
        Whether the basis is periodic

    Attributes
    ----------
    degree : int
    knots : numpy.ndarray
    periodic : bool
    extended_knots : numpy.ndarray
    n_basis : int

    """

    def __init__(self, degree, knots, periodic=False):
        if isinstance(degree, bool) or not isinstance(degree, Integral):
            raise TypeError(f'B-spline degree must be an integer, got {degree!r}')
        if degree < 0:
            raise ValueError('B-spline degree must be non-negative')
        knots = np.array(knots, dtype=float)
        if knots.ndim != 1 or knots.size < 2:
            raise ValueError('B-spline knots must be a 1-D sequence of at '
                             'least two values')
        if not np.all(np.isfinite(knots)):
            raise ValueError('B-spline knots must be finite')
        if np.any(np.diff(knots) <= 0.0):
            raise ValueError('B-spline knots must be strictly increasing')
        periodic = bool(periodic)
        m = knots.size - 1
        if periodic and m < degree + 1:
            raise ValueError(
                f'A periodic B-spline of degree {degree} requires at least '
                f'{degree + 1} intervals, got {m}')
        self._degree = int(degree)
        self._knots = knots
        self._periodic = periodic

        p = self._degree
        if periodic:
            L = knots[-1] - knots[0]
            j = np.arange(1, p + 1)
            before = (knots[m - j] - L)[::-1]
            after = knots[j] + L
            ext = np.concatenate([before, knots, after])
        else:
            ext = np.concatenate([np.full(p, knots[0]), knots,
                                  np.full(p, knots[-1])])
        self._ext = ext
        self._n_ext = m + p
        self._n = m if periodic else m + p
        self._gram = None

    @property
    def degree(self):
        return self._degree

    @property
    def knots(self):
        return self._knots

    @property
    def periodic(self):
        return self._periodic

    @property
    def extended_knots(self):
        return self._ext

    @property
    def n_basis(self):
        return self._n

    def __call__(self, x):
        """Evaluate all basis functions.

        Parameters
        ----------
        x : float or array_like
            Evaluation points. Periodic bases wrap them into
            :math:`[t_0, t_m)`; clamped bases return zero outside
            :math:`[t_0, t_m]`.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(len(x), n_basis)``

        """
        x = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        t0, tm = self._knots[0], self._knots[-1]
        p = self._degree
        if self._periodic:
            xe = t0 + np.mod(x - t0, tm - t0)
            # Guard against round-off pushing the value onto t_m
            xe = np.minimum(xe, np.nextafter(tm, -np.inf))
            inside = np.ones(x.shape, dtype=bool)
        else:
            inside = (x >= t0) & (x <= tm)
            xe = np.where(inside, x, t0)
        # design_matrix only supports the base interval [t_p, t_{n}], which is
        # exactly [t_0, t_m] here.
        full = BSpline.design_matrix(xe, self._ext, p).toarray()
        if self._periodic:
            m = self._n
            out = full[:, :m].copy()
            out[:, :p] += full[:, m:m + p]
        else:
            out = full
        out[~inside] = 0.0
        return out

    def gram_matrix(self):
        r"""Return the Gram matrix :math:`G_{ij} = \int B_i B_j\,dx`.

        The integral is over :math:`[t_0, t_m]` and is evaluated exactly using
        :math:`p + 1` Gauss-Legendre points per interval.

        Returns
        -------
        numpy.ndarray
            Symmetric positive definite array of shape ``(n_basis, n_basis)``

        """
        if self._gram is None:
            xg, wg = np.polynomial.legendre.leggauss(self._degree + 1)
            a = self._knots[:-1, None]
            b = self._knots[1:, None]
            pts = (0.5 * (b - a) * xg + 0.5 * (a + b)).ravel()
            wts = (0.5 * (b - a) * wg).ravel()
            B = self(pts)
            G = B.T @ (B * wts[:, None])
            self._gram = 0.5 * (G + G.T)
        return self._gram.copy()

    def reconstruct(self, moments):
        r"""Convert tally moments to spline coefficients.

        Solves :math:`G c = m` where :math:`m_i = \sum w B_i(x)`.

        Parameters
        ----------
        moments : array_like
            Moments with shape ``(n_basis,)`` or ``(n_basis, k)``

        Returns
        -------
        numpy.ndarray
            Coefficients with the same shape as ``moments``

        """
        moments = np.asarray(moments, dtype=float)
        if moments.ndim not in (1, 2) or moments.shape[0] != self._n:
            raise ValueError(
                f'Moments must have shape ({self._n},) or ({self._n}, k), '
                f'got {moments.shape}')
        return solve(self.gram_matrix(), moments, assume_a='pos')

    def evaluate(self, coefficients, x):
        """Evaluate the spline :math:`\\sum_i c_i B_i(x)`.

        Parameters
        ----------
        coefficients : array_like
            Shape ``(n_basis,)`` or ``(n_basis, k)``
        x : float or array_like
            Evaluation points

        Returns
        -------
        numpy.ndarray
            Shape ``(len(x),)`` or ``(len(x), k)``

        """
        c = np.asarray(coefficients, dtype=float)
        if c.ndim not in (1, 2) or c.shape[0] != self._n:
            raise ValueError(
                f'Coefficients must have shape ({self._n},) or ({self._n}, k), '
                f'got {c.shape}')
        return self(x) @ c
