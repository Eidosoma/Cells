"""P8 flow (CRITERIA §6.1; the run `P8 flow`, variant "flow heat not booked"): the router's flow books no mixing
heat. Builder A's seam (A6): cells.operators.liquid_routing.flow_heat, which the router calls by module attribute at
trace time for every node and collector at each half-step, replaced before the first compile by one that returns
zeros. Nothing else changes, so the energy ledger stops the run (M1, M2)."""

ID = "P8"
CHANGE = (
    "cells.operators.liquid_routing.flow_heat replaced by lambda heat, *, xp: xp.zeros_like(heat), in the run's "
    "own process before the first compile: the router's flow heat is not booked"
)


def apply():
    from cells.operators import liquid_routing

    liquid_routing.flow_heat = lambda heat, *, xp: xp.zeros_like(heat)
