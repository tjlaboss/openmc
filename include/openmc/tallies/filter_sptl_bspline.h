#ifndef OPENMC_TALLIES_FILTER_SPTL_BSPLINE_H
#define OPENMC_TALLIES_FILTER_SPTL_BSPLINE_H

#include <string>

#include "openmc/bspline.h"
#include "openmc/tallies/filter_sptl_expansion.h"
#include "openmc/vector.h"

namespace openmc {

//==============================================================================
//! Gives B-spline moments of the particle's position along a Cartesian axis.
//!
//! The basis is defined by a polynomial degree, a list of breakpoints along
//! the axis, and a flag that makes it periodic. The breakpoints also set the
//! filter's min/max. Each event scores into degree + 1 bins.
//==============================================================================

class SpatialBSplineFilter : public SpatialExpansionFilter {
public:
  //----------------------------------------------------------------------------
  // Constructors, destructors

  ~SpatialBSplineFilter() = default;

  //----------------------------------------------------------------------------
  // Methods

  std::string type_str() const override { return "spatialbspline"; }
  FilterType type() const override { return FilterType::SPATIAL_BSPLINE; }

  //! Reads <axis>, <degree>, <knots>, and <periodic> (optional, default false)
  void from_xml(pugi::xml_node node) override;

  //! Writes type, n_bins, axis, degree, knots, and periodic (as int 0/1)
  void to_statepoint(hid_t filter_group) const override;

  void get_all_bins(const Particle& p, TallyEstimator estimator,
    FilterMatch& match) const override;

  std::string text_label(int bin) const override;

  //----------------------------------------------------------------------------
  // Accessors

  const BSplineBasis& basis() const { return basis_; }

  //! Rebuild the basis and update n_bins_, min_, and max_
  void set_basis(int degree, vector<double> knots, bool periodic);

  int degree() const { return basis_.degree(); }
  const vector<double>& knots() const { return basis_.breakpoints(); }
  bool periodic() const { return basis_.periodic(); }

private:
  BSplineBasis basis_;
};

} // namespace openmc
#endif // OPENMC_TALLIES_FILTER_SPTL_BSPLINE_H
