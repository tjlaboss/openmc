#include "openmc/tallies/filter_circumferential_bspline.h"

#include <cmath>
#include <stdexcept>
#include <utility> // for pair

#include <fmt/core.h>

#include "openmc/capi.h"
#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/hdf5_interface.h"
#include "openmc/surface.h"
#include "openmc/xml_interface.h"

namespace openmc {

void CircumferentialBSplineFilter::set_basis(
  int degree, vector<double> knots)
{
  if (knots.size() < 2) {
    throw std::invalid_argument {
      "Circumferential B-spline filter requires at least two knots."};
  }

  double span = knots.back() - knots.front();
  if (std::abs(span - 2.0 * PI) > 1.0e-10 * 2.0 * PI) {
    throw std::invalid_argument {
      "Circumferential B-spline knots must span exactly one revolution "
      "(2*pi radians)."};
  }
  knots.back() = knots.front() + 2.0 * PI;

  // Construct first so that invalid input leaves the filter unchanged
  BSplineBasis basis(degree, std::move(knots), true);
  basis_ = std::move(basis);
  n_bins_ = basis_.n_basis();
}

void CircumferentialBSplineFilter::from_xml(pugi::xml_node node)
{
  this->surface_from_xml(node);

  int degree = std::stoi(get_node_value(node, "degree"));
  auto knots = get_node_array<double>(node, "knots");

  try {
    this->set_basis(degree, std::move(knots));
  } catch (const std::invalid_argument& e) {
    fatal_error(fmt::format(
      "Invalid circumferential B-spline filter {}: {}", this->id(), e.what()));
  }
}

void CircumferentialBSplineFilter::to_statepoint(hid_t filter_group) const
{
  Filter::to_statepoint(filter_group);
  write_dataset(filter_group, "surface",
    has_surface() ? model::surfaces[surface_index_]->id_ : C_NONE);
  write_dataset(filter_group, "degree", basis_.degree());
  if (!basis_.breakpoints().empty()) {
    write_dataset(filter_group, "knots", basis_.breakpoints());
  }
}

void CircumferentialBSplineFilter::get_all_bins(
  const Particle& p, TallyEstimator estimator, FilterMatch& match) const
{
  if (!has_surface() || p.surface_index() != surface_index_)
    return;

  // An unconfigured filter has no bins
  if (basis_.breakpoints().empty())
    return;

  // Angle in [0, 2*pi); the periodic basis wraps it into the knot range
  double theta = this->affine_transform(p);

  thread_local vector<int> indices;
  thread_local vector<double> values;
  if (!basis_.evaluate(theta, indices, values))
    return;

  for (std::size_t i = 0; i < indices.size(); ++i) {
    match.bins_.push_back(indices[i]);
    match.weights_.push_back(values[i]);
  }
}

std::string CircumferentialBSplineFilter::text_label(int bin) const
{
  return fmt::format(
    "Circumferential B-spline expansion, {}, B{} (degree {})",
    this->surface_label(), bin, basis_.degree());
}

//==============================================================================
// C-API functions
//==============================================================================

std::pair<int, CircumferentialBSplineFilter*> check_circumferential_bspline_filter(
  int32_t index)
{
  int err = verify_filter(index);
  if (err) {
    return {err, nullptr};
  }

  const auto& filt_base = model::tally_filters[index].get();
  auto* filt = dynamic_cast<CircumferentialBSplineFilter*>(filt_base);

  if (!filt) {
    set_errmsg("Not a circumferential B-spline filter.");
    err = OPENMC_E_INVALID_TYPE;
  }
  return {err, filt};
}

extern "C" int openmc_circumferential_bspline_filter_get_degree(
  int32_t index, int* degree)
{
  auto check_result = check_circumferential_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  *degree = filt->degree();
  return 0;
}

extern "C" int openmc_circumferential_bspline_filter_get_knots(
  int32_t index, const double** knots, size_t* n)
{
  auto check_result = check_circumferential_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  *knots = filt->knots().data();
  *n = filt->knots().size();
  return 0;
}

extern "C" int openmc_circumferential_bspline_filter_get_surface(
  int32_t index, int32_t* surface)
{
  auto check_result = check_circumferential_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  return circumferential_filter_get_surface_id(filt, surface);
}

extern "C" int openmc_circumferential_bspline_filter_set_basis(
  int32_t index, int degree, size_t n, const double* knots)
{
  auto check_result = check_circumferential_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  if (n > 0 && !knots) {
    set_errmsg("Knots pointer must not be null.");
    return OPENMC_E_INVALID_ARGUMENT;
  }

  try {
    filt->set_basis(degree, vector<double>(knots, knots + n));
  } catch (const std::invalid_argument& e) {
    set_errmsg(e.what());
    return OPENMC_E_INVALID_ARGUMENT;
  }
  return 0;
}

extern "C" int openmc_circumferential_bspline_filter_set_surface(
  int32_t index, int32_t surface)
{
  auto check_result = check_circumferential_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  return circumferential_filter_set_surface_id(filt, surface);
}

} // namespace openmc
