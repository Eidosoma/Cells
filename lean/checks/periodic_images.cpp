// Optional binary128 cross-check of the stationary lag integral in
// periodic_short_lag.py --thresholds. Requires GNU C++17 and libquadmath.
// This is an independent convergence check. No rigorous error estimate
// is attached to the spatial truncation or the time quadrature here.
#include <cstdio>
#include <quadmath.h>

namespace {
using Real = __float128;
const Real pi = acosq(-1.0Q);

// For width 7/8 the periodic interval overlap equals 3/4 plus the
// overlap of its 1/8 complement. Integrate each triangular image
// against a Gaussian displacement of variance 2 dt u².
Real overlap(Real u, Real dt) {
    constexpr Real a = 1.0Q / 8;
    constexpr Real w = 1 - a;
    if (u == 0) return 1 / w;
    const Real s = sqrtq(2 * dt) * u;
    auto tail = [&](Real y) { return erfcq(y / (s * sqrtq(2.0Q))) / 2; };
    auto pdf = [&](Real y) { return expq(-(y / s) * (y / s) / 2) / sqrtq(2 * pi); };
    Real value = 1 - 2 * a;
    for (int i = 0; i <= 6; ++i) {
        const Real m = i, l = m - a, r = m + a;
        if (l > 18 * s) break;
        const Real left = (a - m) * (tail(l) - tail(m)) + s * (pdf(l) - pdf(m));
        const Real right = (a + m) * (tail(m) - tail(r)) + s * (pdf(r) - pdf(m));
        value += (i == 0 ? 1 : 2) * (left + right);
    }
    return value / (w * w);
}

// Substitute t = u². Split at the corner t = 1 and use the tanh-sinh rule.
Real integral(Real dt, Real lo, Real hi, int n) {
    Real sum = 0;
    for (int j = -4 * n; j <= 4 * n; ++j) {
        const Real x = Real(j) / n;
        const Real r = pi / 2 * sinhq(x);
        const Real u = (hi + lo) / 2 + (hi - lo) / 2 * tanhq(r);
        const Real du = (hi - lo) * pi / 4 * coshq(x) / (coshq(r) * coshq(r));
        const Real f = overlap(u, dt);
        sum += du * 2 * u * (lo == 0 ? 1 : 2 - u * u) * f * f * f;
    }
    return sum / n;
}
}  // namespace

int main() {
    std::puts("ms,subdivisions,debit_uM");
    for (int ms = 12; ms <= 24; ++ms) {
        // The engine receives this step rounded to binary64.
        const Real dt = static_cast<Real>(ms / 1000.0);
        for (int n = 16; n <= 128; n *= 2) {
            const Real amount = (integral(dt, 0, 1, n) + integral(dt, 1, sqrtq(2.0Q), n)) / 4;
            char out[96];
            const int size = quadmath_snprintf(out, sizeof(out), "%.34Qg", amount);
            if (!finiteq(amount) || size <= 0 || size >= int(sizeof(out))) return 1;
            std::printf("%d,%d,%s\n", ms, n, out);
        }
    }
}
