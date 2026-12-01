#include "openmc/tallies/filter_circumferential_legendre.h"

#include <utility> // for pair

#include <fmt/core.h>

#include "openmc/capi.h"
#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/math_functions.h"
#include "openmc/surface.h"

namespace openmc {

void CircumferentialLegendreFilter::set_order(int order)
{
  if (order < 0) {
    throw std::invalid_argument {"Legendre order must be non-negative."};
  }
  order_ = order;
  n_bins_ = order_ + 1;
}

void CircumferentialLegendreFilter::get_all_bins(
  const Particle& p, TallyEstimator estimator, FilterMatch& match) const
{
  if (!has_surface() || p.surface_index() != surface_index_)
    return;

  // Legendre polynomials are evaluated on [-1, 1)
  double x = this->affine_transform(p) / PI - 1.0;

  vector<double> pnx(n_bins_);
  calc_pn_c(order_, x, pnx.data());
  for (int i = 0; i < n_bins_; ++i) {
    match.bins_.push_back(i);
    match.weights_.push_back(pnx[i]);
  }
}

std::string CircumferentialLegendreFilter::text_label(int bin) const
{
  return fmt::format("Circumferential Legendre expansion, {}, P{}",
    this->surface_label(), bin);
}

//==============================================================================
// C-API functions
//==============================================================================

std::pair<int, CircumferentialLegendreFilter*>
check_circumferential_legendre_filter(int32_t index)
{
  int err = verify_filter(index);
  if (err) {
    return {err, nullptr};
  }

  const auto& filt_base = model::tally_filters[index].get();
  auto* filt = dynamic_cast<CircumferentialLegendreFilter*>(filt_base);

  if (!filt) {
    set_errmsg("Not a circumferential Legendre filter.");
    err = OPENMC_E_INVALID_TYPE;
  }
  return {err, filt};
}

extern "C" int openmc_circumferential_legendre_filter_get_order(
  int32_t index, int* order)
{
  auto check_result = check_circumferential_legendre_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  *order = filt->order();
  return 0;
}

extern "C" int openmc_circumferential_legendre_filter_set_order(
  int32_t index, int order)
{
  auto check_result = check_circumferential_legendre_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  filt->set_order(order);
  return 0;
}

extern "C" int openmc_circumferential_legendre_filter_get_surface(
  int32_t index, int32_t* surface)
{
  auto check_result = check_circumferential_legendre_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  return circumferential_filter_get_surface_id(filt, surface);
}

extern "C" int openmc_circumferential_legendre_filter_set_surface(
  int32_t index, int32_t surface)
{
  auto check_result = check_circumferential_legendre_filter(index);
  auto err = check_result.first;
  auto filt = check_result.second;
  if (err)
    return err;

  return circumferential_filter_set_surface_id(filt, surface);
}

} // namespace openmc
