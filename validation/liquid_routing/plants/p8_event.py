"""P8 event (CRITERIA §6.1; the run `P8 event`, variant "event heat not booked"): the router's exchange books no
mixing heat. Builder A's seam (A6): cells.operators.liquid_routing.event_heat, which the router calls by module
attribute at trace time for every holder that receives a portion at an event, replaced before the first compile by
one that returns zeros. Nothing else changes, so the energy ledger stops the run (M1, M2)."""

ID = "P8"
CHANGE = (
    "cells.operators.liquid_routing.event_heat replaced by lambda heat, *, xp: xp.zeros_like(heat), in the run's "
    "own process before the first compile: the router's event (exchange) heat is not booked"
)


def apply():
    from cells.operators import liquid_routing

    liquid_routing.event_heat = lambda heat, *, xp: xp.zeros_like(heat)
