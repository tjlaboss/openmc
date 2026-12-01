"""Load B-spline tallies and reconstruct the underlying functions.

B-spline filters tally moments m_i = sum_k w_k B_i(x_k), which estimate
integral(f B_i dx). Since the basis is not orthogonal, the spline
coefficients c of f(x) = sum_j c_j B_j(x) solve G c = m with the Gram matrix
G_ij = integral(B_i B_j dx). The filters do this through ``reconstruct()``.

Usage:
    python reconstruct.py [statepoint.h5]   # results of build_xml.py
    python reconstruct.py --synthetic       # no OpenMC run needed

The synthetic mode scores sampled events against a known density with the
same filter objects, so the reconstruction can be checked against the truth.

Error bars: neighboring moments are correlated (each event scores into
degree + 1 bins), and OpenMC does not tally cross-bin covariance. The
standard deviations of the moments therefore cannot be propagated through
G^-1 bin by bin, so the reconstructed curves are shown without error bars.
"""
import argparse
import glob

import matplotlib
import numpy as np
import openmc

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_statepoint(path):
    """Read the tallies written by build_xml.py."""
    with openmc.StatePoint(path) as sp:
        circ = sp.get_tally(name="circ bspline")
        spatial = sp.get_tally(name="x bspline")
        hist = sp.get_tally(name="x histogram")

        mesh = hist.find_filter(openmc.MeshFilter).mesh
        edges = np.linspace(mesh.lower_left[0], mesh.upper_right[0], mesh.dimension[0] + 1)
        width = np.diff(edges)

        return {
            "circ": {
                "filter": circ.find_filter(openmc.CircumferentialBSplineFilter),
                "moments": circ.mean.ravel(),
                "companion": sp.get_tally(name="circ total").mean.sum(),
                "truth": None,
            },
            "x": {
                "filter": spatial.find_filter(openmc.SpatialBSplineFilter),
                "moments": spatial.mean.ravel(),
                "companion": None,
                "truth": None,
                "histogram": (edges, hist.mean.ravel() / width, hist.std_dev.ravel() / width),
            },
        }


def rejection_sample(density, lower, upper, peak, n, rng):
    out = np.empty(0)
    while out.size < n:
        x = rng.uniform(lower, upper, 2 * n)
        keep = rng.uniform(0.0, peak, 2 * n) < density(x)
        out = np.concatenate([out, x[keep]])
    return out[:n]


def synthetic(n_events=200_000, seed=1):
    """Score sampled events with the filters' own basis, as the C++ filter would."""
    rng = np.random.default_rng(seed)
    pitch = 1.26

    def circ_true(theta):
        return (1.0 + 0.4 * np.cos(theta) + 0.15 * np.sin(3.0 * theta)) / (2.0 * np.pi)

    x_grid = np.linspace(-pitch / 2, +pitch / 2, 2001)
    x_norm = np.trapezoid(np.exp(-((x_grid - 0.15) / 0.35)**2) + 0.3, x_grid)

    def x_true(x):
        return np.exp(-((x - 0.15) / 0.35)**2) + 0.3

    circ_filt = openmc.CircumferentialBSplineFilter(1, knots=8, degree=3)
    theta = rejection_sample(circ_true, 0.0, 2.0 * np.pi, 1.6 / (2.0 * np.pi), n_events, rng)

    x_filt = openmc.SpatialBSplineFilter.uniform("x", -pitch / 2, +pitch / 2, 8, degree=3)
    x = rejection_sample(x_true, -pitch / 2, +pitch / 2, 1.3, n_events, rng)
    weight = x_norm / n_events

    edges = np.linspace(-pitch / 2, +pitch / 2, 41)
    counts, _ = np.histogram(x, bins=edges)
    width = np.diff(edges)

    return {
        "circ": {
            "filter": circ_filt,
            "moments": circ_filt.basis(theta).sum(axis=0) / n_events,
            "companion": 1.0,
            "truth": circ_true,
        },
        "x": {
            "filter": x_filt,
            "moments": x_filt.basis(x).sum(axis=0) * weight,
            "companion": x_norm,
            "truth": x_true,
            "histogram": (edges, counts * weight / width, np.sqrt(counts) * weight / width),
        },
    }


def reconstruct(name, entry, points):
    """Solve G c = m, print diagnostics, and return f evaluated at ``points``."""
    filt = entry["filter"]
    moments = entry["moments"]
    coeffs = filt.reconstruct(moments)
    gram = filt.gram_matrix()
    values = filt.evaluate(coeffs, points)

    # The basis sums to 1, so integral(f) = 1^T G c = sum(m) up to round-off
    print(name)
    print(f"  basis functions : {filt.num_bins} (degree {filt.degree}, periodic={filt.periodic})")
    print(f"  cond(G)         : {np.linalg.cond(gram):.3e}")
    print(f"  integral of f   : {gram.sum(axis=0) @ coeffs:.6e}")
    print(f"  sum of moments  : {moments.sum():.6e}")
    if entry["companion"] is not None:
        print(f"  companion total : {entry['companion']:.6e}")
    if entry["truth"] is not None:
        err = np.max(np.abs(values - entry["truth"](points)))
        print(f"  max |f - truth| : {err:.3e}")
    print("  coefficients    : " + " ".join(f"{c:.4e}" for c in coeffs))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("statepoint", nargs="?", help="statepoint file (default: latest statepoint.*.h5)")
    parser.add_argument("--synthetic", action="store_true", help="use sampled events with a known density")
    parser.add_argument("--output", default="bspline_reconstruction.png", help="figure file name")
    args = parser.parse_args()

    if args.synthetic:
        data = synthetic()
    else:
        path = args.statepoint
        if path is None:
            candidates = sorted(glob.glob("statepoint.*.h5"))
            if not candidates:
                parser.error("no statepoint.*.h5 found; run build_xml.py and openmc first, or pass --synthetic")
            path = candidates[-1]
        data = load_statepoint(path)

    fig, (ax_c, ax_x) = plt.subplots(1, 2, figsize=(12, 4.5))

    circ = data["circ"]
    theta = np.linspace(0.0, 2.0 * np.pi, 721)
    values = reconstruct("Circumferential B-spline (current)", circ, theta)
    ax_c.plot(theta, values, label="B-spline reconstruction")
    ax_c.axhline(circ["moments"].sum() / (2.0 * np.pi), color="gray", ls="--", label="mean (total / 2$\\pi$)")
    if circ["truth"] is not None:
        ax_c.plot(theta, circ["truth"](theta), "k:", label="true density")
    for knot in circ["filter"].knots:
        ax_c.axvline(knot, color="lightgray", lw=0.5)
    ax_c.set_xlabel("$\\theta$ [rad]")
    ax_c.set_ylabel("net current per radian")
    ax_c.set_xlim(0.0, 2.0 * np.pi)
    ax_c.legend()

    spatial = data["x"]
    x_filt = spatial["filter"]
    xs = np.linspace(x_filt.minimum, x_filt.maximum, 721)
    values = reconstruct("Spatial B-spline (flux along x)", spatial, xs)
    edges, hist, hist_sd = spatial["histogram"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax_x.errorbar(centers, hist, yerr=hist_sd, fmt="none", ecolor="lightgray")
    ax_x.stairs(hist, edges, color="gray", label="histogram / bin width")
    ax_x.plot(xs, values, label="B-spline reconstruction")
    if spatial["truth"] is not None:
        ax_x.plot(xs, spatial["truth"](xs), "k:", label="true density")
    for knot in x_filt.knots:
        ax_x.axvline(knot, color="lightgray", lw=0.5)
    ax_x.set_xlabel("x [cm]")
    ax_x.set_ylabel("flux per cm")
    ax_x.legend()

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
