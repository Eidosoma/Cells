"""P22: forward one-way flux scaled by 1 + 2^-20 in _population_one_way (booked net unchanged).

Implements spec/LAWS.md §11 and spec/CRITERIA.md §5.1 for NEW Plant P22 (`P22 SR-h h=0.00390625`):
wraps `cells.kinds.transporter._population_one_way` to multiply `forward` (`J+`) alone by exact
binary64 `1.0 + 2.0**-20`, leaving `backward` (`J-`), booked net `cycle_count` (`t.j`), and all
ledgers unchanged.

Under D453's `"larger, clamped"` closure on forward-dominant `SR-h` (`F_t > B_t`, `r < 0.5`),
`close_one_way` computes `b = B_t` and `f = B_t + net` without reading `F_t`, so `forward` and
`reverse` remain honest while `cycle_one_way_gap_relative` jumps to `~2^-20` (`~9.54e-7`),
directly probing the D453 larger-direction blind spot (`src/cells/numerics/one_way_split.py:38-40`).
"""

ID = "P22"
CHANGE = (
    "the one-way forward flux scaled by 1 + 2^-20 in _population_one_way "
    "while the booked net is unchanged"
)
FORWARD_SCALE = 1.0 + 2.0**-20  # Exact IEEE-754 binary64 literal.


def apply():
    from cells.kinds import transporter

    original = transporter._population_one_way

    def planted(view, p, *, xp):
        forward, backward = original(view, p, xp=xp)
        return forward * FORWARD_SCALE, backward

    transporter._population_one_way = planted
