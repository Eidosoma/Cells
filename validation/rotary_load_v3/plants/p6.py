"""P6: a drag declared per Hz taken as per rad/s (spec/LAWS.md §11).

Replaces `cells.laws.mechanics.overdamped_rotor.drag_per_rad` so `per == "Hz"` returns
`float(value)` without dividing by `2 * pi` (`P6 H h=0.0625` and `P6 T5f h=0.00390625`).
The declaration keeps `"per": "Hz"` so the echo preserves the world's declared drag pair.
"""

ID = "P6"
CHANGE = "a drag declared per Hz taken as per rad/s"


def apply():
    from cells.laws.mechanics import overdamped_rotor

    original = overdamped_rotor.drag_per_rad

    def planted(value, per):
        return float(value) if per == "Hz" else original(value, per)

    overdamped_rotor.drag_per_rad = planted
