"""Regression test for the spatial and circumferential B-spline filters.

Besides the usual input/results comparison, the B-spline bases form a
partition of unity, so summing a B-spline tally over its bins must reproduce
an unfiltered companion tally scored with the same estimator (history by
history, hence to round-off).
"""
from math import pi

import numpy as np
import openmc
import pytest
from openmc.examples import pwr_pin_cell

from tests.testing_harness import PyAPITestHarness

PITCH = 1.26
HALF = PITCH / 2


class BSplineFilterTestHarness(PyAPITestHarness):

    def _compare_results(self):
        super()._compare_results()

        with openmc.StatePoint(self.statepoint_name) as sp:
            tallies = {t.name: t for t in sp.tallies.values()}

            # Partition of unity: sum over B-spline bins == unfiltered tally
            for name, ref_name in [
                ('circ cubic', 'circ ref'),
                ('circ quad nonuniform', 'circ ref'),
                ('spatial x cubic clamped', 'spatial ref x'),
                ('spatial y quad periodic', 'spatial ref y'),
            ]:
                bspline = tallies[name]
                ref = tallies[ref_name]
                total = bspline.mean.sum(axis=0)
                expected = ref.mean.sum(axis=0)
                # The reference must contain something to compare against
                assert np.any(expected != 0.0), ref_name
                np.testing.assert_allclose(
                    total, expected, rtol=1e-10, atol=1e-14, err_msg=name)

            # Reconstruction of the circumferential current moments
            for name in ('circ cubic', 'circ quad nonuniform'):
                tally = tallies[name]
                filt = tally.find_filter(
                    openmc.CircumferentialBSplineFilter)
                moments = tally.mean.reshape(len(filt.bins), -1)[:, 0]
                coeffs = np.asarray(filt.reconstruct(moments))
                assert np.all(np.isfinite(coeffs)), name
                theta = np.linspace(0.0, 2*pi, 33)
                values = np.asarray(filt.evaluate(coeffs, theta))
                assert np.all(np.isfinite(values)), name


@pytest.fixture
def model():
    model = pwr_pin_cell()
    model.settings.particles = 1000
    model.settings.batches = 10
    model.settings.inactive = 5

    cylinder = next(
        s for s in model.geometry.get_all_surfaces().values()
        if isinstance(s, openmc.ZCylinder) and s.name == 'Fuel OR')

    tallies = []

    def add(name, filters, score, estimator=None):
        t = openmc.Tally(name=name)
        t.filters = filters
        t.scores = [score]
        if estimator is not None:
            t.estimator = estimator
        tallies.append(t)

    # Circumferential tallies (net current across the fuel outer radius)
    add('circ cubic',
        [openmc.CircumferentialBSplineFilter(cylinder, knots=8, degree=3)],
        'current')
    # Non-uniform knots spanning 2*pi, with the first knot rotated
    first = 0.3
    knots = first + 2*pi*np.array(
        [0.0, 0.1, 0.25, 0.4, 0.5, 0.7, 0.85, 1.0])
    add('circ quad nonuniform',
        [openmc.CircumferentialBSplineFilter(cylinder, knots=list(knots),
                                             degree=2)],
        'current')
    add('circ ref', [openmc.SurfaceFilter([cylinder])], 'current')

    # Spatial tallies; spatial expansion filters force collision estimator
    add('spatial x cubic clamped',
        [openmc.SpatialBSplineFilter.uniform('x', -HALF, HALF, 6, degree=3)],
        'flux', 'collision')
    add('spatial y quad periodic',
        [openmc.SpatialBSplineFilter.uniform(
            'y', -HALF, HALF, 5, degree=2, periodic=True)],
        'flux', 'collision')
    # Companions: the P0 Legendre bin is 1 over exactly the same span
    add('spatial ref x',
        [openmc.SpatialLegendreFilter(0, 'x', -HALF, HALF)],
        'flux', 'collision')
    add('spatial ref y',
        [openmc.SpatialLegendreFilter(0, 'y', -HALF, HALF)],
        'flux', 'collision')

    model.tallies = openmc.Tallies(tallies)
    return model


def test_filter_bspline(model):
    harness = BSplineFilterTestHarness('statepoint.10.h5', model)
    harness.main()
