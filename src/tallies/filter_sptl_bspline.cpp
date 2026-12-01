#include "openmc/tallies/filter_sptl_bspline.h"

#include <stdexcept>
#include <utility> // for pair

#include <fmt/core.h>

#include "openmc/capi.h"
#include "openmc/error.h"
#include "openmc/hdf5_interface.h"
#include "openmc/xml_interface.h"

namespace openmc {

void SpatialBSplineFilter::set_basis(
  int degree, vector<double> knots, bool periodic)
{
  // Construct first so that invalid input leaves the filter unchanged
  BSplineBasis basis(degree, std::move(knots), periodic);
  basis_ = std::move(basis);
  n_bins_ = basis_.n_basis();
  min_ = basis_.lower();
  max_ = basis_.upper();
}

void SpatialBSplineFilter::from_xml(pugi::xml_node node)
{
  this->axis_from_xml(node);

  int degree = std::stoi(get_node_value(node, "degree"));
  auto knots = get_node_array<double>(node, "knots");
  bool periodic = false;
  if (check_for_node(node, "periodic")) {
    periodic = get_node_value_bool(node, "periodic");
  }

  try {
    this->set_basis(degree, std::move(knots), periodic);
  } catch (const std::invalid_argument& e) {
    fatal_error(
      fmt::format("Invalid spatial B-spline filter {}: {}", this->id(), e.what()));
  }
}

void SpatialBSplineFilter::to_statepoint(hid_t filter_group) const
{
  Filter::to_statepoint(filter_group);
  write_dataset(filter_group, "axis", this->axis_label());
  write_dataset(filter_group, "degree", basis_.degree());
  if (!basis_.breakpoints().empty()) {
    write_dataset(filter_group, "knots", basis_.breakpoints());
  }
  write_dataset(filter_group, "periodic", basis_.periodic() ? 1 : 0);
}

void SpatialBSplineFilter::get_all_bins(
  const Particle& p, TallyEstimator estimator, FilterMatch& match) const
{
  // An unconfigured filter has no bins
  if (basis_.breakpoints().empty())
    return;

  double x = this->position(p);

  // Periodicity never folds in particles from outside the knot range
  if (x < min_ || x > max_)
    return;

  thread_local vector<int> indices;
  thread_local vector<double> values;
  if (!basis_.evaluate(x, indices, values))
    return;

  for (std::size_t i = 0; i < indices.size(); ++i) {
    match.bins_.push_back(indices[i]);
    match.weights_.push_back(values[i]);
  }
}

std::string SpatialBSplineFilter::text_label(int bin) const
{
  return fmt::format("Spatial B-spline expansion, {} axis, B{} (degree {}{})",
    this->axis_label(), bin, basis_.degree(),
    basis_.periodic() ? ", periodic" : "");
}

//==============================================================================
// C-API functions
//==============================================================================

std::pair<int, SpatialBSplineFilter*> check_sptl_bspline_filter(int32_t index)
{
  // Make sure this is a valid index to an allocated filter.
  int err = verify_filter(index);
  if (err) {
    return {err, nullptr};
  }

  // Get a pointer to the filter and downcast.
  const auto& filt_base = model::tally_filters[index].get();
  auto* filt = dynamic_cast<SpatialBSplineFilter*>(filt_base);

  // Check the filter type.
  if (!filt) {
    set_errmsg("Not a spatial B-spline filter.");
    err = OPENMC_E_INVALID_TYPE;
  }
  return {err, filt};
}

extern "C" int openmc_spatial_bspline_filter_get_axis(int32_t index, int* axis)
{
  auto check_result = check_sptl_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  *axis = static_cast<int>(filt->axis());
  return 0;
}

extern "C" int openmc_spatial_bspline_filter_get_degree(
  int32_t index, int* degree)
{
  auto check_result = check_sptl_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  *degree = filt->degree();
  return 0;
}

extern "C" int openmc_spatial_bspline_filter_get_knots(
  int32_t index, const double** knots, size_t* n)
{
  auto check_result = check_sptl_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  *knots = filt->knots().data();
  *n = filt->knots().size();
  return 0;
}

extern "C" int openmc_spatial_bspline_filter_get_periodic(
  int32_t index, bool* periodic)
{
  auto check_result = check_sptl_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  *periodic = filt->periodic();
  return 0;
}

extern "C" int openmc_spatial_bspline_filter_set_axis(int32_t index, int axis)
{
  auto check_result = check_sptl_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  if (axis < 0 || axis > 2) {
    set_errmsg("Spatial B-spline filter axis must be 0 (x), 1 (y), or 2 (z).");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  filt->set_axis(static_cast<SpatialExpansionFilter::Axis>(axis));
  return 0;
}

extern "C" int openmc_spatial_bspline_filter_set_basis(
  int32_t index, int degree, size_t n, const double* knots, bool periodic)
{
  auto check_result = check_sptl_bspline_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  if (n > 0 && !knots) {
    set_errmsg("Knots pointer must not be null.");
    return OPENMC_E_INVALID_ARGUMENT;
  }

  try {
    filt->set_basis(degree, vector<double>(knots, knots + n), periodic);
  } catch (const std::invalid_argument& e) {
    set_errmsg(e.what());
    return OPENMC_E_INVALID_ARGUMENT;
  }
  return 0;
}

} // namespace openmc
