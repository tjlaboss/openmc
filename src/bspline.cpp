#include "openmc/bspline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace openmc {

namespace {

// Maximum supported degree; allows the evaluation scratch space to live on the
// stack so that evaluate() is allocation-free and thread-safe.
constexpr int MAX_DEGREE = 31;

} // namespace

BSplineBasis::BSplineBasis(
  int degree, vector<double> breakpoints, bool periodic)
  : degree_(degree), breakpoints_(std::move(breakpoints)), periodic_(periodic)
{
  if (degree_ < 0) {
    throw std::invalid_argument(
      "B-spline degree must be non-negative, got " + std::to_string(degree_));
  }
  if (degree_ > MAX_DEGREE) {
    throw std::invalid_argument("B-spline degree must be at most " +
                                std::to_string(MAX_DEGREE) + ", got " +
                                std::to_string(degree_));
  }
  if (breakpoints_.size() < 2) {
    throw std::invalid_argument(
      "B-spline requires at least two breakpoints, got " +
      std::to_string(breakpoints_.size()));
  }
  for (double t : breakpoints_) {
    if (!std::isfinite(t)) {
      throw std::invalid_argument("B-spline breakpoints must be finite.");
    }
  }
  for (std::size_t i = 1; i < breakpoints_.size(); ++i) {
    if (!(breakpoints_[i] > breakpoints_[i - 1])) {
      throw std::invalid_argument(
        "B-spline breakpoints must be strictly increasing.");
    }
  }

  const int m = n_intervals();
  const int p = degree_;
  if (periodic_ && m < p + 1) {
    throw std::invalid_argument(
      "A periodic B-spline of degree " + std::to_string(p) + " requires at " +
      "least " + std::to_string(p + 1) + " intervals, got " +
      std::to_string(m));
  }

  knots_.assign(m + 1 + 2 * p, 0.0);
  for (int i = 0; i <= m; ++i) {
    knots_[p + i] = breakpoints_[i];
  }
  if (periodic_) {
    const double L = breakpoints_.back() - breakpoints_.front();
    for (int j = 1; j <= p; ++j) {
      knots_[p - j] = breakpoints_[m - j] - L;
      knots_[p + m + j] = breakpoints_[j] + L;
    }
  } else {
    for (int j = 1; j <= p; ++j) {
      knots_[p - j] = breakpoints_.front();
      knots_[p + m + j] = breakpoints_.back();
    }
  }
}

int BSplineBasis::n_basis() const
{
  return periodic_ ? n_intervals() : n_intervals() + degree_;
}

bool BSplineBasis::evaluate(
  double x, vector<int>& indices, vector<double>& values) const
{
  indices.clear();
  values.clear();

  if (!std::isfinite(x))
    return false;

  const int p = degree_;
  const int m = n_intervals();
  const double t0 = breakpoints_.front();
  const double tm = breakpoints_.back();

  if (periodic_) {
    const double L = tm - t0;
    x = t0 + std::fmod(x - t0, L);
    if (x < t0)
      x += L;
    if (x >= tm || x < t0)
      x = t0;
  } else if (x < t0 || x > tm) {
    return false;
  }

  // Find interval idx in [0, m-1] with t_idx <= x < t_{idx+1}; x == t_m falls
  // in the last interval.
  int idx = static_cast<int>(std::upper_bound(breakpoints_.begin(),
                               breakpoints_.end(), x) -
                             breakpoints_.begin()) -
            1;
  idx = std::min(std::max(idx, 0), m - 1);
  const int k = p + idx;

  // Cox-de Boor recurrence (Piegl & Tiller, Algorithm A2.2)
  double N[MAX_DEGREE + 1];
  double left[MAX_DEGREE + 1];
  double right[MAX_DEGREE + 1];
  const double* U = knots_.data();
  N[0] = 1.0;
  for (int j = 1; j <= p; ++j) {
    left[j] = x - U[k + 1 - j];
    right[j] = U[k + j] - x;
    double saved = 0.0;
    for (int r = 0; r < j; ++r) {
      double temp = N[r] / (right[r + 1] + left[j - r]);
      N[r] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    N[j] = saved;
  }

  indices.resize(p + 1);
  values.resize(p + 1);
  for (int j = 0; j <= p; ++j) {
    int i = k - p + j;
    indices[j] = periodic_ ? i % m : i;
    values[j] = N[j];
  }
  return true;
}

} // namespace openmc
