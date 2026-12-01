import h5py
import lxml.etree as ET
import numpy as np
import pytest
from scipy.integrate import quad

import openmc
from openmc._bspline import BSplineBasis


KNOTS = [0.0, 1.0, 2.5, 3.0, 4.5, 5.0, 7.0]


def _quad_grid(basis, n=4000):
    """Midpoint-free dense Gauss-Legendre grid over each interval."""
    xg, wg = np.polynomial.legendre.leggauss(basis.degree + 3)
    pts, wts = [], []
    for a, b in zip(basis.knots[:-1], basis.knots[1:]):
        pts.append(0.5*(b - a)*xg + 0.5*(a + b))
        wts.append(0.5*(b - a)*wg)
    return np.concatenate(pts), np.concatenate(wts)


def _make_hdf5_group(tmp_path, items, name='filter 7'):
    path = tmp_path / 'sp.h5'
    with h5py.File(path, 'w') as f:
        g = f.create_group(name)
        for key, val in items.items():
            g.create_dataset(key, data=val)
    return path, name


def test_spatial_bins_clamped_periodic():
    f = openmc.SpatialBSplineFilter('x', KNOTS, degree=3)
    assert f.num_bins == 9
    assert f.bins == [f'B{i}' for i in range(9)]
    assert f.minimum == 0.0 and f.maximum == 7.0
    f = openmc.SpatialBSplineFilter('x', KNOTS, degree=3, periodic=True)
    assert f.num_bins == 6
    f = openmc.SpatialBSplineFilter('y', [0, 1], degree=0)
    assert f.num_bins == 1


def test_extended_knots():
    b = BSplineBasis(2, [0., 1., 3., 4.], False)
    assert list(b.extended_knots) == [0, 0, 0, 1, 3, 4, 4, 4]
    b = BSplineBasis(2, [0., 1., 3., 4.], True)
    assert list(b.extended_knots) == [-3, -1, 0, 1, 3, 4, 5, 7]


def test_validation():
    with pytest.raises(ValueError):
        openmc.SpatialBSplineFilter('w', KNOTS)
    with pytest.raises(ValueError):
        openmc.SpatialBSplineFilter('x', [0.0])
    with pytest.raises(ValueError):
        openmc.SpatialBSplineFilter('x', [0.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        openmc.SpatialBSplineFilter('x', [0.0, 2.0, 1.0])
    with pytest.raises(ValueError):
        openmc.SpatialBSplineFilter('x', KNOTS, degree=-1)
    with pytest.raises(TypeError):
        openmc.SpatialBSplineFilter('x', KNOTS, degree=1.5)
    with pytest.raises(TypeError):
        openmc.SpatialBSplineFilter('x', KNOTS, periodic='yes')
    with pytest.raises(TypeError):
        openmc.SpatialBSplineFilter('x', ['a', 'b'])
    # periodic needs m >= p + 1
    with pytest.raises(ValueError):
        openmc.SpatialBSplineFilter('x', [0., 1., 2.], degree=3, periodic=True)
    f = openmc.SpatialBSplineFilter('x', KNOTS)
    with pytest.raises(AttributeError):
        f.minimum = 1.0
    with pytest.raises(ValueError):
        f.reconstruct(np.ones(3))


@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('degree', [0, 1, 3])
def test_partition_of_unity(periodic, degree):
    b = BSplineBasis(degree, KNOTS, periodic)
    x = np.linspace(0.0, 7.0, 301)
    B = b(x)
    assert B.shape == (301, b.n_basis)
    assert np.allclose(B.sum(axis=1), 1.0)
    assert np.all(B >= -1e-14)
    # Outside is zero (clamped or periodic evaluation outside is zero too for
    # the unwrapped point only when clamped)
    if not periodic:
        assert np.all(b([-0.5, 7.5]) == 0.0)
    # right end included
    assert b([7.0]).sum() == pytest.approx(1.0)


def test_periodic_wrap():
    b = BSplineBasis(3, KNOTS, True)
    x = np.array([0.3, 1.7, 6.9])
    assert np.allclose(b(x), b(x + 7.0))
    assert np.allclose(b(x), b(x - 14.0))


def test_xml_roundtrip_spatial():
    f = openmc.SpatialBSplineFilter('z', KNOTS, degree=2, periodic=True,
                                    filter_id=11)
    elem = f.to_xml_element()
    assert elem.get('type') == 'spatialbspline'
    assert elem.find('axis').text == 'z'
    assert elem.find('degree').text == '2'
    assert elem.find('periodic').text == 'true'
    assert [float(v) for v in elem.find('knots').text.split()] == KNOTS
    g = openmc.Filter.from_xml_element(elem)
    assert isinstance(g, openmc.SpatialBSplineFilter)
    assert g == f and g.id == 11
    assert g.periodic and g.degree == 2 and g.axis == 'z'
    assert np.array_equal(g.knots, f.knots)
    # Also through string serialization
    g = openmc.Filter.from_xml_element(ET.fromstring(ET.tostring(elem)))
    assert g == f


def test_xml_roundtrip_circumferential():
    f = openmc.CircumferentialBSplineFilter(5, 6, degree=2, filter_id=12)
    elem = f.to_xml_element()
    assert elem.get('type') == 'circumferentialbspline'
    assert elem.find('surface').text == '5'
    assert elem.find('periodic') is None
    g = openmc.Filter.from_xml_element(elem)
    assert isinstance(g, openmc.CircumferentialBSplineFilter)
    assert g == f and g.surface == 5
    assert np.allclose(g.knots, f.knots, rtol=1e-14)


def test_hdf5_roundtrip_spatial(tmp_path):
    path, name = _make_hdf5_group(tmp_path, {
        'type': np.bytes_('spatialbspline'), 'n_bins': 6,
        'axis': np.bytes_('y'), 'degree': 3, 'knots': np.array(KNOTS),
        'periodic': 1})
    with h5py.File(path, 'r') as f:
        flt = openmc.Filter.from_hdf5(f[name])
    assert isinstance(flt, openmc.SpatialBSplineFilter)
    assert flt.id == 7 and flt.axis == 'y' and flt.periodic
    assert flt.degree == 3 and flt.num_bins == 6
    assert np.array_equal(flt.knots, KNOTS)


def test_hdf5_roundtrip_circumferential(tmp_path):
    knots = np.linspace(0, 2*np.pi, 9)
    path, name = _make_hdf5_group(tmp_path, {
        'type': np.bytes_('circumferentialbspline'), 'n_bins': 8,
        'surface': 4, 'degree': 3, 'knots': knots})
    with h5py.File(path, 'r') as f:
        flt = openmc.Filter.from_hdf5(f[name])
    assert isinstance(flt, openmc.CircumferentialBSplineFilter)
    assert flt.surface == 4 and flt.num_bins == 8 and flt.periodic
    assert np.array_equal(flt.knots, knots)

    # wrong type
    path, name = _make_hdf5_group(tmp_path, {'type': np.bytes_('legendre')})
    with h5py.File(path, 'r') as f:
        with pytest.raises(ValueError):
            openmc.SpatialBSplineFilter.from_hdf5(f[name])


def test_uniform():
    f = openmc.SpatialBSplineFilter.uniform('x', -1.0, 3.0, 4, degree=2)
    assert np.allclose(f.knots, [-1, 0, 1, 2, 3])
    assert f.num_bins == 6


def test_merge():
    a = openmc.SpatialBSplineFilter('x', KNOTS)
    b = openmc.SpatialBSplineFilter('x', KNOTS)
    assert a.can_merge(b)
    assert a.merge(b) == a
    for other in (openmc.SpatialBSplineFilter('y', KNOTS),
                  openmc.SpatialBSplineFilter('x', KNOTS, degree=2),
                  openmc.SpatialBSplineFilter('x', KNOTS, periodic=True),
                  openmc.SpatialBSplineFilter('x', KNOTS[:-1]),
                  openmc.SpatialLegendreFilter(2, 'x', 0., 1.)):
        assert not a.can_merge(other)
        with pytest.raises(ValueError):
            a.merge(other)
    c = openmc.CircumferentialBSplineFilter(3, 8)
    assert c.merge(openmc.CircumferentialBSplineFilter(3, 8)) == c
    with pytest.raises(ValueError):
        c.merge(openmc.CircumferentialBSplineFilter(4, 8))
    with pytest.raises(ValueError):
        c.merge(openmc.CircumferentialBSplineFilter(3, 6))


def test_hash_repr():
    a = openmc.SpatialBSplineFilter('x', KNOTS)
    b = openmc.SpatialBSplineFilter('x', KNOTS)
    assert hash(a) == hash(b)
    assert hash(a) != hash(openmc.SpatialBSplineFilter('y', KNOTS))
    assert 'SpatialBSplineFilter' in repr(a)


@pytest.mark.parametrize('degree,periodic', [(0, False), (1, False),
                                             (3, False), (3, True),
                                             (2, True)])
def test_gram_matrix(degree, periodic):
    b = BSplineBasis(degree, KNOTS, periodic)
    G = b.gram_matrix()
    assert G.shape == (b.n_basis, b.n_basis)
    assert np.allclose(G, G.T)
    assert np.all(np.linalg.eigvalsh(G) > 0)

    # Row sums equal integral of B_i (partition of unity)
    x, w = _quad_grid(b)
    B = b(x)
    assert np.allclose(G.sum(axis=1), B.T @ w, rtol=1e-12)
    # Brute-force G
    assert np.allclose(G, B.T @ (B * w[:, None]), rtol=1e-11, atol=1e-14)
    # Total integral of 1 is the length
    assert G.sum() == pytest.approx(7.0)
    # Independent check with scipy quad for one entry
    val = quad(lambda t: b([t])[0, 1]**2, 0, 7, points=KNOTS, limit=200)[0]
    assert G[1, 1] == pytest.approx(val, rel=1e-8)


def _roundtrip(flt, lo, hi):
    n = flt.num_bins
    rng = np.random.default_rng(1)
    c = rng.normal(size=n)
    xs, ws = _quad_grid(flt.basis)
    f = flt.evaluate(c, xs)
    moments = flt.basis(xs).T @ (ws * f)
    assert np.allclose(flt.reconstruct(moments), c, atol=1e-10)

    # Multi-column
    C = rng.normal(size=(n, 3))
    F = flt.evaluate(C, xs)
    M = flt.basis(xs).T @ (ws[:, None] * F)
    assert np.allclose(flt.reconstruct(M), C, atol=1e-10)


def test_reconstruct_clamped():
    _roundtrip(openmc.SpatialBSplineFilter('x', KNOTS, degree=3), 0, 7)


def test_reconstruct_periodic():
    _roundtrip(openmc.SpatialBSplineFilter('x', KNOTS, degree=3,
                                           periodic=True), 0, 7)


def test_reconstruct_circumferential():
    _roundtrip(openmc.CircumferentialBSplineFilter(2, 8, degree=3), 0,
               2*np.pi)


def test_gram_method_delegation():
    f = openmc.SpatialBSplineFilter('x', KNOTS)
    assert np.array_equal(f.gram_matrix(), f.basis.gram_matrix())


def test_circumferential_knots():
    f = openmc.CircumferentialBSplineFilter(3)
    assert f.num_bins == 8 and f.periodic
    assert np.allclose(f.knots, np.linspace(0, 2*np.pi, 9))
    f = openmc.CircumferentialBSplineFilter(3, 5, degree=1)
    assert f.num_bins == 5

    # rotated first knot
    knots = np.linspace(-np.pi/3, 2*np.pi - np.pi/3, 7)
    f = openmc.CircumferentialBSplineFilter(3, knots, degree=2)
    assert f.knots[0] == pytest.approx(-np.pi/3)
    assert f.num_bins == 6

    with pytest.raises(ValueError):
        openmc.CircumferentialBSplineFilter(3, [0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        openmc.CircumferentialBSplineFilter(3, [0.0, 2*np.pi + 0.01])
    with pytest.raises(ValueError):
        openmc.CircumferentialBSplineFilter(3, 0)
    with pytest.raises(AttributeError):
        f.periodic = False
    with pytest.raises(ValueError):
        # periodic needs at least degree + 1 intervals
        openmc.CircumferentialBSplineFilter(3, 3, degree=3)


def test_circumferential_surface():
    cyl = openmc.ZCylinder(surface_id=9, r=1.0)
    assert openmc.CircumferentialBSplineFilter(cyl).surface == 9
    assert openmc.CircumferentialBSplineFilter(9).surface == 9
    with pytest.raises(TypeError):
        openmc.CircumferentialBSplineFilter(openmc.Sphere())
    with pytest.raises(ValueError):
        openmc.CircumferentialBSplineFilter(-1)
    assert openmc.CircumferentialLegendreFilter(cyl, 2).surface == 9
