// Optional binary128 cross-check of the stationary and displaced lag
// integrals in periodic_short_lag.py. Requires GNU C++17 and libquadmath.
// This is an independent convergence check. No rigorous error estimate
// is attached to the spatial truncation or the time quadrature here.
#include <cstdio>
#include <cstring>
#include <quadmath.h>

namespace {
using Real = __float128;
const Real pi = acosq(-1.0Q);

// For width 7/8 the periodic interval overlap equals 3/4 plus the
// overlap of its 1/8 complement. Integrate each triangular image
// against a Gaussian displacement of variance 2 dt u².
Real overlap(Real u, Real dt, Real displacement = 0) {
    constexpr Real a = 1.0Q / 8;
    constexpr Real w = 1 - a;
    if (u == 0) return displacement == 0 ? 1 / w : (1 - 2 * a) / (w * w);
    const Real s = sqrtq(2 * dt) * u;
    auto tail = [&](Real y) { return erfcq(y / (s * sqrtq(2.0Q))) / 2; };
    auto pdf = [&](Real y) { return expq(-(y / s) * (y / s) / 2) / sqrtq(2 * pi); };
    Real value = 1 - 2 * a;
    // Only the unshifted image train is symmetric about the origin.
    for (int i = displacement == 0 ? 0 : -6; i <= 6; ++i) {
        const Real m = fabsq(i + displacement), l = m - a, r = m + a;
        if (l > 18 * s) continue;
        const Real left = (a - m) * (tail(l) - tail(m)) + s * (pdf(l) - pdf(m));
        const Real right = (a + m) * (tail(m) - tail(r)) + s * (pdf(r) - pdf(m));
        value += (displacement == 0 && i != 0 ? 2 : 1) * (left + right);
    }
    return value / (w * w);
}

// Substitute t = u². Split at the corner t = 1 and use the tanh-sinh rule.
Real integral(Real dt, Real lo, Real hi, int n, Real displacement) {
    Real sum = 0;
    for (int j = -4 * n; j <= 4 * n; ++j) {
        const Real x = Real(j) / n;
        const Real r = pi / 2 * sinhq(x);
        const Real u = (hi + lo) / 2 + (hi - lo) / 2 * tanhq(r);
        const Real du = (hi - lo) * pi / 4 * coshq(x) / (coshq(r) * coshq(r));
        const Real f = overlap(u, dt);
        if (displacement == 0) {
            sum += du * 2 * u * (lo == 0 ? 1 : 2 - u * u) * f * f * f;
        } else {
            const Real g = overlap(u, dt, displacement);
            const Real t = u * u;
            const Real along = lo == 0 ? (1 - t) * f + t * g : (2 - t) * g;
            sum += du * 2 * u * along * f * f;
        }
    }
    return sum / n;
}
}  // namespace

int main(int argc, char** argv) {
    const bool moving = argc == 2 && std::strcmp(argv[1], "--moving") == 0;
    if (argc != 1 && !moving) return 2;
    if (moving) std::printf("quarters,");
    std::puts("ms,subdivisions,debit_uM");
    for (int ms = 12; ms <= 24; ++ms) {
        if (moving && ms != 16 && ms != 20) continue;
        // The engine receives this step rounded to binary64.
        const Real dt = static_cast<Real>(ms / 1000.0);
        for (int q = moving ? 1 : 0; q <= (moving ? 2 : 0); ++q) {
            const Real d = Real(q) / 4;
            for (int n = 16; n <= 128; n *= 2) {
                const Real amount =
                    (integral(dt, 0, 1, n, d) + integral(dt, 1, sqrtq(2.0Q), n, d)) / 4;
                char out[96];
                const int size = quadmath_snprintf(out, sizeof(out), "%.34Qg", amount);
                if (!finiteq(amount) || size <= 0 || size >= int(sizeof(out))) return 1;
                if (moving) std::printf("%d,", q);
                std::printf("%d,%d,%s\n", ms, n, out);
            }
        }
    }
}
