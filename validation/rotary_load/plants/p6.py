"""P6: a drag declared per Hz taken as per rad/s.

The rotor's one conversion of a declared drag (cells.laws.mechanics.overdamped_rotor.drag_per_rad) reads a drag per
Hz (torque per revolution per second) as if it were per rad/s, so γ is 2π times too large. The declaration is kept
and written back as declared ({"value", "per": "Hz"}), so the echo is the world's own pair (TABLE.md §4).
"""

ID = "P6"
CHANGE = "a drag declared per Hz taken as per rad/s"


def apply():
    from cells.laws.mechanics import overdamped_rotor

    original = overdamped_rotor.drag_per_rad

    def planted(value, per):
        return float(value) if per == "Hz" else original(value, per)

    overdamped_rotor.drag_per_rad = planted
