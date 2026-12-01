#ifndef OPENMC_TALLIES_FILTER_CIRCUMFERENTIAL_BSPLINE_H
#define OPENMC_TALLIES_FILTER_CIRCUMFERENTIAL_BSPLINE_H

#include <string>

#include "openmc/bspline.h"
#include "openmc/tallies/filter_circumferential_expansion.h"
#include "openmc/vector.h"

namespace openmc {

//==============================================================================
//! Gives periodic B-spline moments of a particle's azimuthal position about an
//! axis-aligned cylinder.
//!
//! The basis is always periodic. The knots are azimuthal angles in radians,
//! strictly increasing, and spanning exactly one revolution
//! (knots.back() - knots.front() == 2*pi). The first knot may be nonzero to
//! rotate the basis. Each event scores into degree + 1 bins.
//==============================================================================

class CircumferentialBSplineFilter : public CircumferentialExpansionFilter {
public:
  //----------------------------------------------------------------------------
  // Constructors, destructors

  ~CircumferentialBSplineFilter() = default;

  //----------------------------------------------------------------------------
  // Methods

  std::string type_str() const override { return "circumferentialbspline"; }
  FilterType type() const override
  {
    return FilterType::CIRCUMFERENTIAL_BSPLINE;
  }

  //! Reads <surface>, <degree>, and <knots>
  void from_xml(pugi::xml_node node) override;

  //! Writes type, n_bins, surface, degree, and knots
  void to_statepoint(hid_t filter_group) const override;

  void get_all_bins(const Particle& p, TallyEstimator estimator,
    FilterMatch& match) const override;

  std::string text_label(int bin) const override;

  //----------------------------------------------------------------------------
  // Accessors

  const BSplineBasis& basis() const { return basis_; }

  //! Rebuild the (periodic) basis and update n_bins_
  void set_basis(int degree, vector<double> knots);

  int degree() const { return basis_.degree(); }
  const vector<double>& knots() const { return basis_.breakpoints(); }

private:
  BSplineBasis basis_;
};

} // namespace openmc
#endif // OPENMC_TALLIES_FILTER_CIRCUMFERENTIAL_BSPLINE_H
