#include <cmath>
#include <stdexcept>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "openmc/bspline.h"
#include "openmc/vector.h"

using namespace openmc;

namespace {

const vector<double> uniform_bp {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
const vector<double> nonuniform_bp {-1.0, -0.5, 0.2, 0.9, 1.3, 2.0, 3.1};

// Evaluate and expand the sparse result into a dense vector
vector<double> dense(const BSplineBasis& b, double x)
{
  vector<int> idx;
  vector<double> val;
  vector<double> out(b.n_basis(), 0.0);
  REQUIRE(b.evaluate(x, idx, val));
  for (size_t j = 0; j < idx.size(); ++j)
    out[idx[j]] += val[j];
  return out;
}

} // namespace

TEST_CASE("B-spline partition of unity and non-negativity")
{
  for (const auto& bp : {uniform_bp, nonuniform_bp}) {
    for (bool periodic : {false, true}) {
      for (int p = 0; p <= 4; ++p) {
        BSplineBasis b(p, bp, periodic);
        double lo = b.lower();
        double hi = b.upper();
        for (int i = 0; i <= 500; ++i) {
          double x = lo + (hi - lo) * i / 500.0;
          vector<int> idx;
          vector<double> val;
          REQUIRE(b.evaluate(x, idx, val));
          REQUIRE(static_cast<int>(idx.size()) == p + 1);
          REQUIRE(static_cast<int>(val.size()) == p + 1);
          double sum = 0.0;
          for (size_t j = 0; j < idx.size(); ++j) {
            REQUIRE(val[j] >= 0.0);
            REQUIRE(idx[j] >= 0);
            REQUIRE(idx[j] < b.n_basis());
            sum += val[j];
          }
          REQUIRE_THAT(sum, Catch::Matchers::WithinAbs(1.0, 1e-13));
        }
      }
    }
  }
}

TEST_CASE("B-spline n_basis")
{
  for (int p = 0; p <= 4; ++p) {
    BSplineBasis c(p, nonuniform_bp, false);
    BSplineBasis q(p, nonuniform_bp, true);
    REQUIRE(c.n_intervals() == 6);
    REQUIRE(c.n_basis() == 6 + p);
    REQUIRE(q.n_basis() == 6);
    REQUIRE(c.degree() == p);
  }
}

TEST_CASE("B-spline clamped end values")
{
  for (int p = 0; p <= 4; ++p) {
    BSplineBasis b(p, nonuniform_bp, false);
    auto lo = dense(b, b.lower());
    auto hi = dense(b, b.upper());
    REQUIRE_THAT(lo.front(), Catch::Matchers::WithinAbs(1.0, 1e-14));
    REQUIRE_THAT(hi.back(), Catch::Matchers::WithinAbs(1.0, 1e-14));
  }
}

TEST_CASE("B-spline out of domain")
{
  vector<int> idx {1};
  vector<double> val {1.0};
  BSplineBasis b(3, nonuniform_bp, false);
  REQUIRE_FALSE(b.evaluate(-1.0001, idx, val));
  REQUIRE(idx.empty());
  REQUIRE(val.empty());
  REQUIRE_FALSE(b.evaluate(3.1001, idx, val));
  REQUIRE(idx.empty());
  REQUIRE(val.empty());
}

TEST_CASE("B-spline periodic wrapping")
{
  for (int p = 0; p <= 4; ++p) {
    BSplineBasis b(p, nonuniform_bp, true);
    double L = b.upper() - b.lower();
    for (double x : {-0.9, 0.0, 0.35, 1.3, 2.9}) {
      auto ref = dense(b, x);
      for (double shift : {1.0, -3.0}) {
        auto v = dense(b, x + shift * L);
        for (size_t i = 0; i < ref.size(); ++i)
          REQUIRE_THAT(v[i], Catch::Matchers::WithinAbs(ref[i], 1e-11));
      }
    }
    // The upper end of the domain is the same as the lower end
    auto a = dense(b, b.lower());
    auto c = dense(b, b.upper());
    for (size_t i = 0; i < a.size(); ++i)
      REQUIRE_THAT(c[i], Catch::Matchers::WithinAbs(a[i], 1e-14));
  }
}

TEST_CASE("B-spline periodic seam continuity")
{
  const double eps = 1e-9;
  for (int p = 1; p <= 4; ++p) {
    BSplineBasis b(p, nonuniform_bp, true);
    auto a = dense(b, b.lower() + eps);
    auto c = dense(b, b.upper() - eps);
    for (size_t i = 0; i < a.size(); ++i)
      REQUIRE_THAT(a[i], Catch::Matchers::WithinAbs(c[i], 1e-7));
  }
}

TEST_CASE("B-spline uniform periodic cubic at a knot")
{
  BSplineBasis b(3, uniform_bp, true);
  vector<int> idx;
  vector<double> val;
  REQUIRE(b.evaluate(2.0, idx, val));
  REQUIRE(val.size() == 4);
  auto d = dense(b, 2.0);
  // At a knot, one function is 2/3, two are 1/6, and the rest vanish
  int n_two_thirds = 0;
  int n_sixth = 0;
  int n_zero = 0;
  for (double v : d) {
    if (std::abs(v - 2.0 / 3.0) < 1e-14)
      ++n_two_thirds;
    else if (std::abs(v - 1.0 / 6.0) < 1e-14)
      ++n_sixth;
    else if (std::abs(v) < 1e-14)
      ++n_zero;
  }
  REQUIRE(n_two_thirds == 1);
  REQUIRE(n_sixth == 2);
  REQUIRE(n_zero == 3);
}

TEST_CASE("B-spline degree zero")
{
  BSplineBasis b(0, nonuniform_bp, false);
  vector<int> idx;
  vector<double> val;
  REQUIRE(b.evaluate(0.5, idx, val));
  REQUIRE(idx.size() == 1);
  REQUIRE(idx[0] == 2);
  REQUIRE(val[0] == 1.0);
  REQUIRE(b.evaluate(3.1, idx, val));
  REQUIRE(idx[0] == 5);
}

TEST_CASE("B-spline invalid inputs")
{
  REQUIRE_THROWS_AS(BSplineBasis(-1, uniform_bp, false), std::invalid_argument);
  REQUIRE_THROWS_AS(
    BSplineBasis(2, vector<double> {1.0}, false), std::invalid_argument);
  REQUIRE_THROWS_AS(
    BSplineBasis(2, vector<double> {}, false), std::invalid_argument);
  REQUIRE_THROWS_AS(
    BSplineBasis(1, vector<double> {0.0, 1.0, 1.0, 2.0}, false),
    std::invalid_argument);
  REQUIRE_THROWS_AS(
    BSplineBasis(1, vector<double> {0.0, 2.0, 1.0}, false),
    std::invalid_argument);
  REQUIRE_THROWS_AS(
    BSplineBasis(1, vector<double> {0.0, NAN, 2.0}, false),
    std::invalid_argument);
  REQUIRE_THROWS_AS(
    BSplineBasis(1, vector<double> {0.0, 1.0, INFINITY}, false),
    std::invalid_argument);
  // Periodic needs m >= p + 1
  REQUIRE_THROWS_AS(BSplineBasis(3, vector<double> {0.0, 1.0, 2.0, 3.0}, true),
    std::invalid_argument);
  REQUIRE_NOTHROW(BSplineBasis(2, vector<double> {0.0, 1.0, 2.0, 3.0}, true));
}

TEST_CASE("B-spline scipy reference values")
{
  SECTION("Non-uniform clamped cubic")
  {
    BSplineBasis b(3, {0.0, 0.5, 0.7, 1.6, 2.0, 3.5}, false);
    REQUIRE(b.n_basis() == 8);
    struct Case {
      double x;
      vector<double> ref;
    };
    vector<Case> cases {
      {0.2,
        {0.216, 0.51951020408163262, 0.25020408163265312, 0.014285714285714289,
          0, 0, 0, 0}},
      {0.5,
        {0, 0.081632653061224456, 0.69515306122448983, 0.2232142857142857, 0,
          0, 0, 0}},
      {0.9,
        {0, 0, 0.21654040404040403, 0.62370823620823623, 0.15730935730935736,
          0.0024420024420024442, 0, 0}},
      {1.7,
        {0, 0, 0, 0.034615384615384638, 0.66159629843840373,
          0.30309579617058841, 0.0006925207756232661, 0}},
      {2.5,
        {0, 0, 0, 0, 0.12531328320802004, 0.50872796025150602,
          0.32892171950343696, 0.037037037037037035}},
      {3.3,
        {0, 0, 0, 0, 0.0010025062656641634, 0.037754034208327902,
          0.31028049656304524, 0.65096296296296263}}};
    for (const auto& c : cases) {
      auto v = dense(b, c.x);
      for (size_t i = 0; i < v.size(); ++i)
        REQUIRE_THAT(v[i], Catch::Matchers::WithinAbs(c.ref[i], 1e-12));
    }
  }

  SECTION("Non-uniform periodic quadratic")
  {
    BSplineBasis b(2, {-1.0, -0.5, 0.2, 0.9, 1.3, 2.0}, true);
    REQUIRE(b.n_basis() == 5);
    struct Case {
      double x;
      vector<double> ref;
    };
    vector<Case> cases {
      {-1.0,
        {0.41666666666666669, 0.58333333333333337, 0, 0, 0}},
      {-0.7,
        {0.066666666666666638, 0.78333333333333333, 0.15000000000000005, 0,
          0}},
      {0.0,
        {0, 0.04761904761904763, 0.69727891156462585, 0.25510204081632654,
          0}},
      {0.5,
        {0, 0, 0.16326530612244902, 0.71985157699443425,
          0.11688311688311687}},
      {1.1,
        {0.090909090909090967, 0, 0, 0.09090909090909087,
          0.81818181818181823}},
      {1.9,
        {0.55844155844155852, 0.42857142857142844, 0, 0,
          0.012987012987013009}},
      // Wrapped: 2.5 -> -0.5
      {2.5, {0, 0.58333333333333337, 0.41666666666666669, 0, 0}},
      // Wrapped: -2.3 -> 0.7
      {-2.3,
        {0, 0, 0.040816326530612179, 0.63450834879406293,
          0.32467532467532495}}};
    for (const auto& c : cases) {
      auto v = dense(b, c.x);
      for (size_t i = 0; i < v.size(); ++i)
        REQUIRE_THAT(v[i], Catch::Matchers::WithinAbs(c.ref[i], 1e-12));
    }
  }
}
