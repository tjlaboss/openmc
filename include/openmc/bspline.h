//! \file bspline.h
//! \brief B-spline basis evaluation (optionally periodic)

#ifndef OPENMC_BSPLINE_H
#define OPENMC_BSPLINE_H

#include "openmc/vector.h"

namespace openmc {

//==============================================================================
//! A B-spline basis of a given polynomial degree on a set of breakpoints.
//!
//! The user supplies the breakpoints t_0 < t_1 < ... < t_m, which divide the
//! domain [t_0, t_m] into m intervals. The full knot vector is then extended
//! by \c degree knots on each side:
//!
//! - Non-periodic (clamped): t_0 and t_m are each repeated \c degree more
//!   times. The basis has m + degree functions. Positions outside [t_0, t_m]
//!   are not in the domain. The right end t_m is included and evaluated in the
//!   last interval.
//! - Periodic: the interval widths wrap around, so the knots below t_0 are
//!   t_{m-j} - (t_m - t_0) and the knots above t_m are t_j + (t_m - t_0). The
//!   basis has m functions, and requires m >= degree + 1. Positions anywhere
//!   on the real line are wrapped into [t_0, t_m).
//!
//! At every position in the domain, exactly degree + 1 basis functions are
//! nonzero, they are all non-negative, and they sum to one.
//==============================================================================

class BSplineBasis {
public:
  //----------------------------------------------------------------------------
  // Constructors

  BSplineBasis() = default;

  //! \param[in] degree  Polynomial degree p (>= 0)
  //! \param[in] breakpoints  Strictly increasing breakpoints t_0 < ... < t_m
  //!   (at least two values)
  //! \param[in] periodic  Whether the basis wraps around the domain
  //! \throws std::invalid_argument if the inputs are invalid
  BSplineBasis(int degree, vector<double> breakpoints, bool periodic);

  //----------------------------------------------------------------------------
  // Methods

  //! Evaluate the nonzero basis functions at a position.
  //!
  //! \param[in] x  Position at which to evaluate the basis
  //! \param[out] indices  Resized to degree + 1 and filled with the indices
  //!   (in [0, n_basis())) of the nonzero basis functions
  //! \param[out] values  Resized to degree + 1 and filled with the values of
  //!   those basis functions
  //! \return false (and leaves the outputs empty) if a non-periodic basis is
  //!   evaluated outside [t_0, t_m]; true otherwise
  bool evaluate(double x, vector<int>& indices, vector<double>& values) const;

  //----------------------------------------------------------------------------
  // Accessors

  int degree() const { return degree_; }
  const vector<double>& breakpoints() const { return breakpoints_; }
  bool periodic() const { return periodic_; }

  //! Number of intervals m between breakpoints
  int n_intervals() const { return static_cast<int>(breakpoints_.size()) - 1; }

  //! Number of basis functions: m + degree (clamped) or m (periodic)
  int n_basis() const;

  double lower() const { return breakpoints_.front(); }
  double upper() const { return breakpoints_.back(); }

private:
  //----------------------------------------------------------------------------
  // Data members

  int degree_ {0};
  vector<double> breakpoints_;
  bool periodic_ {false};

  //! Full extended knot vector of size m + 1 + 2 * degree; knots_[degree_ + i]
  //! is breakpoint t_i.
  vector<double> knots_;
};

} // namespace openmc
#endif // OPENMC_BSPLINE_H
