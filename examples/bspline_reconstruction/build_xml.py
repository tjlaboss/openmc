"""Build an off-center pin cell with B-spline tallies.

The fuel pin is shifted in +x so that the moderator is thicker on the -x
side. This makes both the net current around the fuel surface and the flux
along x asymmetric, which gives the reconstruction something to resolve.

Run ``openmc`` afterwards, then ``python reconstruct.py``.
"""
import openmc
from openmc.examples import pwr_pin_cell

OFFSET = 0.15
NUM_INTERVALS_CIRC = 8
NUM_INTERVALS_X = 8
NUM_MESH_BINS = 40

model = pwr_pin_cell()
model.settings.batches = 50
model.settings.inactive = 10
model.settings.particles = 10000

surfaces = model.geometry.get_all_surfaces().values()
cylinders = {s.name: s for s in surfaces if isinstance(s, openmc.ZCylinder)}
for cyl in cylinders.values():
    cyl.x0 = OFFSET
fuel_or = cylinders["Fuel OR"]

planes = {s.name: s for s in surfaces if isinstance(s, (openmc.XPlane, openmc.YPlane))}
x_min = planes["left"].x0
x_max = planes["right"].x0
y_min = planes["bottom"].y0
y_max = planes["top"].y0

# Net current around the fuel outer radius, periodic cubic B-splines in theta
circ = openmc.Tally(name="circ bspline")
circ.filters = [openmc.CircumferentialBSplineFilter(fuel_or, knots=NUM_INTERVALS_CIRC, degree=3)]
circ.scores = ["current"]

circ_total = openmc.Tally(name="circ total")
circ_total.filters = [openmc.SurfaceFilter([fuel_or])]
circ_total.scores = ["current"]

# Flux along x, clamped cubic B-splines over the full cell width
spatial = openmc.Tally(name="x bspline")
spatial.filters = [openmc.SpatialBSplineFilter.uniform("x", x_min, x_max, NUM_INTERVALS_X, degree=3)]
spatial.scores = ["flux"]
spatial.estimator = "collision"

# Fine histogram along x as an independent reference
mesh = openmc.RegularMesh()
mesh.dimension = [NUM_MESH_BINS, 1, 1]
mesh.lower_left = [x_min, y_min, -1.0e50]
mesh.upper_right = [x_max, y_max, +1.0e50]
histogram = openmc.Tally(name="x histogram")
histogram.filters = [openmc.MeshFilter(mesh)]
histogram.scores = ["flux"]

model.tallies = openmc.Tallies([circ, circ_total, spatial, histogram])
model.export_to_xml()
