# The rotary-load format sample

The builder's own table code (validation/rotary_load/: worlds.py, driver.py, exporter.py, sample.py), run on invented
worlds, with every JSON number replaced by a meaningless one of its type (an integer by 7, a real by 0.5: `arm`,
`steps`, `seed` and `step_index` among them) and every string, boolean and null kept (TABLE.md §7). Each list keeps its
length, and each `record_sha256` and `SHA256SUMS` line is formed again over the replaced files. Nothing here is a
value of the engine's: no number, length, order or equality may be read from it.

**What it covers:** a completed run of each arm 3 to 6; a turned and a free rotor; a refused run of each kind
(`domain`, `definition`, `harness`) and a stopped run (`check`); the restart (`restart`); a plant with its `host_patch`;
the retry folder (`table-retry/`); and the register's lanes. The entries' (status, refusal kind) found:
(completed, None), (refused, check), (refused, definition), (refused, domain), (refused, harness).

**Files:** `table/table_arm3.json` to `table/table_arm6.json`, `table/records/<run name>.json`, `table/SHA256SUMS`;
`table-retry/table_arm4.json`, `table-retry/table_arm6.json`, `table-retry/records/`, `table-retry/SHA256SUMS`.
`SHA256SUMS` lists the tables alone, one line each: 64 lowercase hex digits, two spaces, the file's name.

## Every key and type of a table, to the leaf

`runs` is an object keyed by run name, written here as `<run>`; a list's items are written `[]`.

| Key | Type |
| --- | --- |
| `arm` | integer |
| `kind` | string |
| `missing[]` | list (empty) |
| `runs.<run>.checks` | object (empty) |
| `runs.<run>.checks.charge.residual` | real |
| `runs.<run>.checks.charge.tolerance` | real |
| `runs.<run>.checks.electrode.residual` | real |
| `runs.<run>.checks.electrode.tolerance` | real |
| `runs.<run>.checks.electrode_work.residual` | real |
| `runs.<run>.checks.electrode_work.tolerance` | real |
| `runs.<run>.checks.energy.residual` | real |
| `runs.<run>.checks.energy.tolerance` | real |
| `runs.<run>.checks.global_charge.residual` | real |
| `runs.<run>.checks.global_charge.tolerance` | real |
| `runs.<run>.checks.local.residual` | real |
| `runs.<run>.checks.local.tolerance` | real |
| `runs.<run>.checks.metabolic_work.residual` | real |
| `runs.<run>.checks.metabolic_work.tolerance` | real |
| `runs.<run>.checks.outside.residual` | real |
| `runs.<run>.checks.outside.tolerance` | real |
| `runs.<run>.checks.reservoir_work.residual` | real |
| `runs.<run>.checks.reservoir_work.tolerance` | real |
| `runs.<run>.checks.rotor_energy.residual` | real |
| `runs.<run>.checks.rotor_energy.tolerance` | real |
| `runs.<run>.checks.rotor_turns.residual` | real |
| `runs.<run>.checks.rotor_turns.tolerance` | real |
| `runs.<run>.checks.total.residual` | real |
| `runs.<run>.checks.total.tolerance` | real |
| `runs.<run>.definition.execution.backend` | string |
| `runs.<run>.definition.execution.capacity` | integer |
| `runs.<run>.definition.execution.channel_capacity` | integer |
| `runs.<run>.definition.execution.dt` | real |
| `runs.<run>.definition.execution.edge_capacity` | integer |
| `runs.<run>.definition.execution.energy_check.check` | string |
| `runs.<run>.definition.execution.energy_check.integration_error_cap` | real |
| `runs.<run>.definition.execution.extracellular_capacity` | integer |
| `runs.<run>.definition.execution.face_capacity` | integer |
| `runs.<run>.definition.execution.field_solver` | string |
| `runs.<run>.definition.execution.jit` | boolean |
| `runs.<run>.definition.execution.material_balance_atol_fmol.counter_ion` | real |
| `runs.<run>.definition.execution.material_balance_atol_fmol.inert` | real |
| `runs.<run>.definition.execution.material_balance_atol_fmol.ion` | real |
| `runs.<run>.definition.execution.max_steps` | integer |
| `runs.<run>.definition.execution.max_trace_bytes` | integer |
| `runs.<run>.definition.execution.membrane_capacity` | integer |
| `runs.<run>.definition.execution.precision` | string |
| `runs.<run>.definition.execution.solver` | string |
| `runs.<run>.definition.experiment.calcium_pump_controls[]` | list (empty) |
| `runs.<run>.definition.experiment.channel_controls[]` | list (empty) |
| `runs.<run>.definition.experiment.end_time` | real |
| `runs.<run>.definition.experiment.junction_controls[]` | list (empty) |
| `runs.<run>.definition.experiment.membrane_controls[].membrane_id` | string |
| `runs.<run>.definition.experiment.membrane_controls[].schedule[].availability` | real |
| `runs.<run>.definition.experiment.membrane_controls[].schedule[].time` | real |
| `runs.<run>.definition.experiment.observation_times[]` | real |
| `runs.<run>.definition.experiment.pump_controls[]` | list (empty) |
| `runs.<run>.definition.experiment.rotor_controls[].lock[].locked` | integer |
| `runs.<run>.definition.experiment.rotor_controls[].lock[].time` | real |
| `runs.<run>.definition.experiment.rotor_controls[].rotor_id` | string |
| `runs.<run>.definition.experiment.rotor_controls[].torque[].time` | real |
| `runs.<run>.definition.experiment.rotor_controls[].torque[].torque_pN_nm` | real |
| `runs.<run>.definition.lane_0.execution.backend` | string |
| `runs.<run>.definition.lane_0.execution.chunk_events` | integer |
| `runs.<run>.definition.lane_0.execution.mode` | string |
| `runs.<run>.definition.lane_0.execution.molecule_capacity` | integer |
| `runs.<run>.definition.lane_0.execution.place_capacity` | integer |
| `runs.<run>.definition.lane_0.execution.precision` | string |
| `runs.<run>.definition.lane_0.execution.step_capacity` | integer |
| `runs.<run>.definition.lane_0.execution.stream.branch` | integer |
| `runs.<run>.definition.lane_0.execution.stream.environment` | integer |
| `runs.<run>.definition.lane_0.execution.stream.lineage` | integer |
| `runs.<run>.definition.lane_0.execution.stream.seed` | integer |
| `runs.<run>.definition.lane_0.execution.unroll` | integer |
| `runs.<run>.definition.lane_0.experiment.event_limit` | integer |
| `runs.<run>.definition.lane_0.experiment.observation_times_s[]` | list (empty) |
| `runs.<run>.definition.lane_0.experiment.row_every_events` | integer |
| `runs.<run>.definition.lane_0.experiment.time_horizon_s` | real |
| `runs.<run>.definition.lane_0.experiment.trace` | boolean |
| `runs.<run>.definition.lane_0.experiment.uniforms` | boolean |
| `runs.<run>.definition.lane_0.model.id` | string |
| `runs.<run>.definition.lane_0.model.world.conventions.condensed_measure` | string |
| `runs.<run>.definition.lane_0.model.world.conventions.empty_catalyst_phase` | string |
| `runs.<run>.definition.lane_0.model.world.conventions.free_energy_form` | string |
| `runs.<run>.definition.lane_0.model.world.conventions.last_molecule` | string |
| `runs.<run>.definition.lane_0.model.world.conventions.lumen_volume` | string |
| `runs.<run>.definition.lane_0.model.world.conventions.membrane_kinetics` | string |
| `runs.<run>.definition.lane_0.model.world.founder.M@membrane` | integer |
| `runs.<run>.definition.lane_0.model.world.founder.R0@pool` | integer |
| `runs.<run>.definition.lane_0.model.world.founder.R1@pool` | integer |
| `runs.<run>.definition.lane_0.model.world.founder.R2@pool` | integer |
| `runs.<run>.definition.lane_0.model.world.free_energy[].law` | string |
| `runs.<run>.definition.lane_0.model.world.phases.membrane.species[]` | string |
| `runs.<run>.definition.lane_0.model.world.phases.pool.species[].held_mM` | real |
| `runs.<run>.definition.lane_0.model.world.phases.pool.species[].id` | string |
| `runs.<run>.definition.lane_0.model.world.phases.pool.species[].kind` | string |
| `runs.<run>.definition.lane_0.model.world.phases.pool.volume_L` | real |
| `runs.<run>.definition.lane_0.model.world.species[].catalogue` | null |
| `runs.<run>.definition.lane_0.model.world.species[].evidence` | null |
| `runs.<run>.definition.lane_0.model.world.species[].id` | string |
| `runs.<run>.definition.lane_0.model.world.species[].moieties.d` | integer |
| `runs.<run>.definition.lane_0.model.world.species[].moieties.l` | integer |
| `runs.<run>.definition.lane_0.model.world.species[].moieties.m` | integer |
| `runs.<run>.definition.lane_0.model.world.species[].moieties.r` | integer |
| `runs.<run>.definition.lane_0.model.world.species[].standard_mu_RT.bilayer` | real |
| `runs.<run>.definition.lane_0.model.world.species[].standard_mu_RT.solution` | real |
| `runs.<run>.definition.lane_0.model.world.steps[].forward_rate_per_s` | real |
| `runs.<run>.definition.lane_0.model.world.steps[].id` | string |
| `runs.<run>.definition.lane_0.model.world.steps[].law` | string |
| `runs.<run>.definition.lane_0.model.world.steps[].phase` | string |
| `runs.<run>.definition.lane_0.model.world.steps[].products.D_lo` | integer |
| `runs.<run>.definition.lane_0.model.world.steps[].products.L_hi` | integer |
| `runs.<run>.definition.lane_0.model.world.steps[].products.R0` | integer |
| `runs.<run>.definition.lane_0.model.world.steps[].products.R1` | integer |
| `runs.<run>.definition.lane_0.model.world.steps[].products.R2` | integer |
| `runs.<run>.definition.lane_0.model.world.steps[].reactants.D_hi` | integer |
| `runs.<run>.definition.lane_0.model.world.steps[].reactants.L_lo` | integer |
| `runs.<run>.definition.lane_0.model.world.steps[].reactants.R0` | integer |
| `runs.<run>.definition.lane_0.model.world.steps[].reactants.R1` | integer |
| `runs.<run>.definition.lane_0.model.world.steps[].reactants.R2` | integer |
| `runs.<run>.definition.lane_0.model.world.units.standard_concentration_mM` | real |
| `runs.<run>.definition.lane_0.model.world.units.temperature_K` | real |
| `runs.<run>.definition.lane_0.model.world.units.time` | string |
| `runs.<run>.definition.lane_0.schema_version` | integer |
| `runs.<run>.definition.lanes` | integer |
| `runs.<run>.definition.lanes_differ_in` | string |
| `runs.<run>.definition.model.cells[].fixed_charge_equivalent_fmol` | real |
| `runs.<run>.definition.model.cells[].id` | string |
| `runs.<run>.definition.model.cells[].initial_amount_fmol.counter_ion` | real |
| `runs.<run>.definition.model.cells[].initial_amount_fmol.inert` | real |
| `runs.<run>.definition.model.cells[].initial_amount_fmol.ion` | real |
| `runs.<run>.definition.model.cells[].initial_charge_C` | real |
| `runs.<run>.definition.model.cells[].volume_pL` | real |
| `runs.<run>.definition.model.channels[]` | list (empty) |
| `runs.<run>.definition.model.closure.gauge_reference` | null, string |
| `runs.<run>.definition.model.closure.law` | string |
| `runs.<run>.definition.model.extracellular[].boundary_potential_V` | real |
| `runs.<run>.definition.model.extracellular[].fixed_charge_equivalent_fmol` | real |
| `runs.<run>.definition.model.extracellular[].id` | string |
| `runs.<run>.definition.model.extracellular[].initial_amount_fmol.counter_ion` | real |
| `runs.<run>.definition.model.extracellular[].initial_amount_fmol.inert` | real |
| `runs.<run>.definition.model.extracellular[].initial_amount_fmol.ion` | real |
| `runs.<run>.definition.model.extracellular[].initial_charge_C` | real |
| `runs.<run>.definition.model.extracellular[].reservoir` | boolean |
| `runs.<run>.definition.model.extracellular[].volume_pL` | real |
| `runs.<run>.definition.model.faces[]` | list (empty) |
| `runs.<run>.definition.model.id` | string |
| `runs.<run>.definition.model.junctions[]` | list (empty) |
| `runs.<run>.definition.model.membranes[].area_m2` | real |
| `runs.<run>.definition.model.membranes[].calcium_pump` | null |
| `runs.<run>.definition.model.membranes[].capacitance_F` | real |
| `runs.<run>.definition.model.membranes[].id` | string |
| `runs.<run>.definition.model.membranes[].inside` | string |
| `runs.<run>.definition.model.membranes[].law` | string |
| `runs.<run>.definition.model.membranes[].outside` | string |
| `runs.<run>.definition.model.membranes[].permeability_m_per_s.counter_ion` | real |
| `runs.<run>.definition.model.membranes[].permeability_m_per_s.inert` | real |
| `runs.<run>.definition.model.membranes[].permeability_m_per_s.ion` | real |
| `runs.<run>.definition.model.membranes[].pump` | null |
| `runs.<run>.definition.model.species[].id` | string |
| `runs.<run>.definition.model.species[].valence` | integer |
| `runs.<run>.definition.model.temperature_K` | real |
| `runs.<run>.definition.model.transporters.populations[]` | list (empty) |
| `runs.<run>.definition.model.transporters.populations[].capacity_fmol_s` | real |
| `runs.<run>.definition.model.transporters.populations[].held_rows[]` | list (empty) |
| `runs.<run>.definition.model.transporters.populations[].held_rows[][]` | string |
| `runs.<run>.definition.model.transporters.populations[].host` | string |
| `runs.<run>.definition.model.transporters.populations[].id` | string |
| `runs.<run>.definition.model.transporters.populations[].law` | string |
| `runs.<run>.definition.model.transporters.populations[].one_way` | boolean |
| `runs.<run>.definition.model.transporters.populations[].orientation.N` | string |
| `runs.<run>.definition.model.transporters.populations[].parameters.load_share` | real |
| `runs.<run>.definition.model.transporters.populations[].parameters.steps_per_turn` | integer |
| `runs.<run>.definition.model.transporters.populations[].parameters.voltage_share` | real |
| `runs.<run>.definition.model.transporters.populations[].roles.ion` | string |
| `runs.<run>.definition.model.transporters.rotors[].count` | integer |
| `runs.<run>.definition.model.transporters.rotors[].drag.per` | string |
| `runs.<run>.definition.model.transporters.rotors[].drag.value` | real |
| `runs.<run>.definition.model.transporters.rotors[].external_source` | string |
| `runs.<run>.definition.model.transporters.rotors[].host` | string |
| `runs.<run>.definition.model.transporters.rotors[].id` | string |
| `runs.<run>.definition.model.transporters.rotors[].turned_by` | string |
| `runs.<run>.definition.schema_version` | integer |
| `runs.<run>.execution.energy_check` | null |
| `runs.<run>.execution.energy_check.cap` | real |
| `runs.<run>.execution.energy_check.id` | string |
| `runs.<run>.execution.energy_check.other` | object (empty) |
| `runs.<run>.execution.material_tolerance_fmol` | null, real |
| `runs.<run>.host_patch` | null |
| `runs.<run>.host_patch.change` | string |
| `runs.<run>.host_patch.id` | string |
| `runs.<run>.host_patch.sha256` | string |
| `runs.<run>.ids.kinds[]` | list (empty), string |
| `runs.<run>.ids.laws[]` | list (empty), string |
| `runs.<run>.ids.model` | string |
| `runs.<run>.ids.operators[]` | list (empty) |
| `runs.<run>.ids.solver` | string |
| `runs.<run>.inputs.end_s` | real |
| `runs.<run>.inputs.ion` | null |
| `runs.<run>.inputs.ion.held` | boolean |
| `runs.<run>.inputs.ion.start_mM.N` | real |
| `runs.<run>.inputs.ion.start_mM.P` | real |
| `runs.<run>.inputs.ion.valence` | integer, real |
| `runs.<run>.inputs.ion.volumes_pL` | null |
| `runs.<run>.inputs.ion.volumes_pL.N` | real |
| `runs.<run>.inputs.ion.volumes_pL.P` | real |
| `runs.<run>.inputs.lock[][]` | integer, real |
| `runs.<run>.inputs.membrane` | null |
| `runs.<run>.inputs.membrane.capacitance_pF` | real |
| `runs.<run>.inputs.membrane.start_voltage_mV` | real |
| `runs.<run>.inputs.population` | null |
| `runs.<run>.inputs.population.capacity_fmol_s` | real |
| `runs.<run>.inputs.population.load_share` | real |
| `runs.<run>.inputs.population.slip` | null |
| `runs.<run>.inputs.population.steps_per_turn` | integer |
| `runs.<run>.inputs.population.voltage_share` | real |
| `runs.<run>.inputs.register.drive_kBT` | real |
| `runs.<run>.inputs.register.drive_share` | real |
| `runs.<run>.inputs.register.lanes` | integer |
| `runs.<run>.inputs.register.load_kBT` | real |
| `runs.<run>.inputs.register.load_share` | real |
| `runs.<run>.inputs.register.rate_per_s` | real |
| `runs.<run>.inputs.register.states` | integer |
| `runs.<run>.inputs.rotor.count` | integer |
| `runs.<run>.inputs.rotor.drag.per` | string |
| `runs.<run>.inputs.rotor.drag.value` | real |
| `runs.<run>.inputs.rotor.turned` | boolean |
| `runs.<run>.inputs.step_s` | null, real |
| `runs.<run>.inputs.temperature_K` | real |
| `runs.<run>.inputs.torque_pN_nm[][]` | real |
| `runs.<run>.lanes` | object (empty) |
| `runs.<run>.lanes.final[]` | integer |
| `runs.<run>.lanes.forward[]` | integer |
| `runs.<run>.lanes.heat[]` | real |
| `runs.<run>.lanes.reservoir_work[]` | real |
| `runs.<run>.lanes.reverse[]` | integer |
| `runs.<run>.lanes.start[]` | integer |
| `runs.<run>.lanes.supplied_drive_hi[]` | integer |
| `runs.<run>.lanes.supplied_drive_lo[]` | integer |
| `runs.<run>.lanes.supplied_load_hi[]` | integer |
| `runs.<run>.lanes.supplied_load_lo[]` | integer |
| `runs.<run>.plant` | null, string |
| `runs.<run>.record` | string |
| `runs.<run>.record_sha256` | string |
| `runs.<run>.refusal` | null |
| `runs.<run>.refusal.kind` | string |
| `runs.<run>.refusal.message` | string |
| `runs.<run>.refusal.time_s` | null, real |
| `runs.<run>.restart` | null |
| `runs.<run>.restart.step_index` | integer |
| `runs.<run>.restart.through` | string |
| `runs.<run>.restart.time_s` | real |
| `runs.<run>.seed` | integer, null |
| `runs.<run>.series` | object (empty) |
| `runs.<run>.series.V_PN[]` | real |
| `runs.<run>.series.drag_heat[]` | real |
| `runs.<run>.series.external_work[]` | real |
| `runs.<run>.series.forward[]` | real |
| `runs.<run>.series.kinetic_heat[]` | real |
| `runs.<run>.series.n_N[]` | real |
| `runs.<run>.series.n_P[]` | real |
| `runs.<run>.series.omega[]` | real |
| `runs.<run>.series.population_work[]` | real |
| `runs.<run>.series.reverse[]` | real |
| `runs.<run>.series.theta[]` | real |
| `runs.<run>.source.blas_threads` | integer |
| `runs.<run>.source.checkout_dirty` | boolean |
| `runs.<run>.source.engine_revision` | string |
| `runs.<run>.source.jax` | string |
| `runs.<run>.source.machine` | string |
| `runs.<run>.source.numpy` | string |
| `runs.<run>.source.python` | string |
| `runs.<run>.source.scipy` | string |
| `runs.<run>.source.snapshot` | string |
| `runs.<run>.source.snapshot_patch_sha256` | string |
| `runs.<run>.status` | string |
| `runs.<run>.step_s` | null, real |
| `runs.<run>.steps` | integer, null |
| `runs.<run>.t[]` | list (empty), real |
| `runs.<run>.variant` | null, string |
| `runs.<run>.world` | string |
| `units.amount` | string |
| `units.angle` | string |
| `units.energy` | string |
| `units.register_count` | string |
| `units.register_energy` | string |
| `units.speed` | string |
| `units.time` | string |
| `units.voltage` | string |

## Every key and type of a record, to the leaf

A record is the driver's (`kind`, `run`, `arm`, `job`, `entry`, `extra`); its `entry` is the table's entry without
`record` and `record_sha256`, and `extra` is recorded for the checker, never read by the judge.

| Key | Type |
| --- | --- |
| `arm` | integer |
| `entry.checks` | object (empty) |
| `entry.checks.charge.residual` | real |
| `entry.checks.charge.tolerance` | real |
| `entry.checks.electrode.residual` | real |
| `entry.checks.electrode.tolerance` | real |
| `entry.checks.electrode_work.residual` | real |
| `entry.checks.electrode_work.tolerance` | real |
| `entry.checks.energy.residual` | real |
| `entry.checks.energy.tolerance` | real |
| `entry.checks.global_charge.residual` | real |
| `entry.checks.global_charge.tolerance` | real |
| `entry.checks.local.residual` | real |
| `entry.checks.local.tolerance` | real |
| `entry.checks.metabolic_work.residual` | real |
| `entry.checks.metabolic_work.tolerance` | real |
| `entry.checks.outside.residual` | real |
| `entry.checks.outside.tolerance` | real |
| `entry.checks.reservoir_work.residual` | real |
| `entry.checks.reservoir_work.tolerance` | real |
| `entry.checks.rotor_energy.residual` | real |
| `entry.checks.rotor_energy.tolerance` | real |
| `entry.checks.rotor_turns.residual` | real |
| `entry.checks.rotor_turns.tolerance` | real |
| `entry.checks.total.residual` | real |
| `entry.checks.total.tolerance` | real |
| `entry.definition.execution.backend` | string |
| `entry.definition.execution.capacity` | integer |
| `entry.definition.execution.channel_capacity` | integer |
| `entry.definition.execution.dt` | real |
| `entry.definition.execution.edge_capacity` | integer |
| `entry.definition.execution.energy_check.check` | string |
| `entry.definition.execution.energy_check.integration_error_cap` | real |
| `entry.definition.execution.extracellular_capacity` | integer |
| `entry.definition.execution.face_capacity` | integer |
| `entry.definition.execution.field_solver` | string |
| `entry.definition.execution.jit` | boolean |
| `entry.definition.execution.material_balance_atol_fmol.counter_ion` | real |
| `entry.definition.execution.material_balance_atol_fmol.inert` | real |
| `entry.definition.execution.material_balance_atol_fmol.ion` | real |
| `entry.definition.execution.max_steps` | integer |
| `entry.definition.execution.max_trace_bytes` | integer |
| `entry.definition.execution.membrane_capacity` | integer |
| `entry.definition.execution.precision` | string |
| `entry.definition.execution.solver` | string |
| `entry.definition.experiment.calcium_pump_controls[]` | list (empty) |
| `entry.definition.experiment.channel_controls[]` | list (empty) |
| `entry.definition.experiment.end_time` | real |
| `entry.definition.experiment.junction_controls[]` | list (empty) |
| `entry.definition.experiment.membrane_controls[].membrane_id` | string |
| `entry.definition.experiment.membrane_controls[].schedule[].availability` | real |
| `entry.definition.experiment.membrane_controls[].schedule[].time` | real |
| `entry.definition.experiment.observation_times[]` | real |
| `entry.definition.experiment.pump_controls[]` | list (empty) |
| `entry.definition.experiment.rotor_controls[].lock[].locked` | integer |
| `entry.definition.experiment.rotor_controls[].lock[].time` | real |
| `entry.definition.experiment.rotor_controls[].rotor_id` | string |
| `entry.definition.experiment.rotor_controls[].torque[].time` | real |
| `entry.definition.experiment.rotor_controls[].torque[].torque_pN_nm` | real |
| `entry.definition.lane_0.execution.backend` | string |
| `entry.definition.lane_0.execution.chunk_events` | integer |
| `entry.definition.lane_0.execution.mode` | string |
| `entry.definition.lane_0.execution.molecule_capacity` | integer |
| `entry.definition.lane_0.execution.place_capacity` | integer |
| `entry.definition.lane_0.execution.precision` | string |
| `entry.definition.lane_0.execution.step_capacity` | integer |
| `entry.definition.lane_0.execution.stream.branch` | integer |
| `entry.definition.lane_0.execution.stream.environment` | integer |
| `entry.definition.lane_0.execution.stream.lineage` | integer |
| `entry.definition.lane_0.execution.stream.seed` | integer |
| `entry.definition.lane_0.execution.unroll` | integer |
| `entry.definition.lane_0.experiment.event_limit` | integer |
| `entry.definition.lane_0.experiment.observation_times_s[]` | list (empty) |
| `entry.definition.lane_0.experiment.row_every_events` | integer |
| `entry.definition.lane_0.experiment.time_horizon_s` | real |
| `entry.definition.lane_0.experiment.trace` | boolean |
| `entry.definition.lane_0.experiment.uniforms` | boolean |
| `entry.definition.lane_0.model.id` | string |
| `entry.definition.lane_0.model.world.conventions.condensed_measure` | string |
| `entry.definition.lane_0.model.world.conventions.empty_catalyst_phase` | string |
| `entry.definition.lane_0.model.world.conventions.free_energy_form` | string |
| `entry.definition.lane_0.model.world.conventions.last_molecule` | string |
| `entry.definition.lane_0.model.world.conventions.lumen_volume` | string |
| `entry.definition.lane_0.model.world.conventions.membrane_kinetics` | string |
| `entry.definition.lane_0.model.world.founder.M@membrane` | integer |
| `entry.definition.lane_0.model.world.founder.R0@pool` | integer |
| `entry.definition.lane_0.model.world.founder.R1@pool` | integer |
| `entry.definition.lane_0.model.world.founder.R2@pool` | integer |
| `entry.definition.lane_0.model.world.free_energy[].law` | string |
| `entry.definition.lane_0.model.world.phases.membrane.species[]` | string |
| `entry.definition.lane_0.model.world.phases.pool.species[].held_mM` | real |
| `entry.definition.lane_0.model.world.phases.pool.species[].id` | string |
| `entry.definition.lane_0.model.world.phases.pool.species[].kind` | string |
| `entry.definition.lane_0.model.world.phases.pool.volume_L` | real |
| `entry.definition.lane_0.model.world.species[].catalogue` | null |
| `entry.definition.lane_0.model.world.species[].evidence` | null |
| `entry.definition.lane_0.model.world.species[].id` | string |
| `entry.definition.lane_0.model.world.species[].moieties.d` | integer |
| `entry.definition.lane_0.model.world.species[].moieties.l` | integer |
| `entry.definition.lane_0.model.world.species[].moieties.m` | integer |
| `entry.definition.lane_0.model.world.species[].moieties.r` | integer |
| `entry.definition.lane_0.model.world.species[].standard_mu_RT.bilayer` | real |
| `entry.definition.lane_0.model.world.species[].standard_mu_RT.solution` | real |
| `entry.definition.lane_0.model.world.steps[].forward_rate_per_s` | real |
| `entry.definition.lane_0.model.world.steps[].id` | string |
| `entry.definition.lane_0.model.world.steps[].law` | string |
| `entry.definition.lane_0.model.world.steps[].phase` | string |
| `entry.definition.lane_0.model.world.steps[].products.D_lo` | integer |
| `entry.definition.lane_0.model.world.steps[].products.L_hi` | integer |
| `entry.definition.lane_0.model.world.steps[].products.R0` | integer |
| `entry.definition.lane_0.model.world.steps[].products.R1` | integer |
| `entry.definition.lane_0.model.world.steps[].products.R2` | integer |
| `entry.definition.lane_0.model.world.steps[].reactants.D_hi` | integer |
| `entry.definition.lane_0.model.world.steps[].reactants.L_lo` | integer |
| `entry.definition.lane_0.model.world.steps[].reactants.R0` | integer |
| `entry.definition.lane_0.model.world.steps[].reactants.R1` | integer |
| `entry.definition.lane_0.model.world.steps[].reactants.R2` | integer |
| `entry.definition.lane_0.model.world.units.standard_concentration_mM` | real |
| `entry.definition.lane_0.model.world.units.temperature_K` | real |
| `entry.definition.lane_0.model.world.units.time` | string |
| `entry.definition.lane_0.schema_version` | integer |
| `entry.definition.lanes` | integer |
| `entry.definition.lanes_differ_in` | string |
| `entry.definition.model.cells[].fixed_charge_equivalent_fmol` | real |
| `entry.definition.model.cells[].id` | string |
| `entry.definition.model.cells[].initial_amount_fmol.counter_ion` | real |
| `entry.definition.model.cells[].initial_amount_fmol.inert` | real |
| `entry.definition.model.cells[].initial_amount_fmol.ion` | real |
| `entry.definition.model.cells[].initial_charge_C` | real |
| `entry.definition.model.cells[].volume_pL` | real |
| `entry.definition.model.channels[]` | list (empty) |
| `entry.definition.model.closure.gauge_reference` | null, string |
| `entry.definition.model.closure.law` | string |
| `entry.definition.model.extracellular[].boundary_potential_V` | real |
| `entry.definition.model.extracellular[].fixed_charge_equivalent_fmol` | real |
| `entry.definition.model.extracellular[].id` | string |
| `entry.definition.model.extracellular[].initial_amount_fmol.counter_ion` | real |
| `entry.definition.model.extracellular[].initial_amount_fmol.inert` | real |
| `entry.definition.model.extracellular[].initial_amount_fmol.ion` | real |
| `entry.definition.model.extracellular[].initial_charge_C` | real |
| `entry.definition.model.extracellular[].reservoir` | boolean |
| `entry.definition.model.extracellular[].volume_pL` | real |
| `entry.definition.model.faces[]` | list (empty) |
| `entry.definition.model.id` | string |
| `entry.definition.model.junctions[]` | list (empty) |
| `entry.definition.model.membranes[].area_m2` | real |
| `entry.definition.model.membranes[].calcium_pump` | null |
| `entry.definition.model.membranes[].capacitance_F` | real |
| `entry.definition.model.membranes[].id` | string |
| `entry.definition.model.membranes[].inside` | string |
| `entry.definition.model.membranes[].law` | string |
| `entry.definition.model.membranes[].outside` | string |
| `entry.definition.model.membranes[].permeability_m_per_s.counter_ion` | real |
| `entry.definition.model.membranes[].permeability_m_per_s.inert` | real |
| `entry.definition.model.membranes[].permeability_m_per_s.ion` | real |
| `entry.definition.model.membranes[].pump` | null |
| `entry.definition.model.species[].id` | string |
| `entry.definition.model.species[].valence` | integer |
| `entry.definition.model.temperature_K` | real |
| `entry.definition.model.transporters.populations[]` | list (empty) |
| `entry.definition.model.transporters.populations[].capacity_fmol_s` | real |
| `entry.definition.model.transporters.populations[].held_rows[]` | list (empty) |
| `entry.definition.model.transporters.populations[].held_rows[][]` | string |
| `entry.definition.model.transporters.populations[].host` | string |
| `entry.definition.model.transporters.populations[].id` | string |
| `entry.definition.model.transporters.populations[].law` | string |
| `entry.definition.model.transporters.populations[].one_way` | boolean |
| `entry.definition.model.transporters.populations[].orientation.N` | string |
| `entry.definition.model.transporters.populations[].parameters.load_share` | real |
| `entry.definition.model.transporters.populations[].parameters.steps_per_turn` | integer |
| `entry.definition.model.transporters.populations[].parameters.voltage_share` | real |
| `entry.definition.model.transporters.populations[].roles.ion` | string |
| `entry.definition.model.transporters.rotors[].count` | integer |
| `entry.definition.model.transporters.rotors[].drag.per` | string |
| `entry.definition.model.transporters.rotors[].drag.value` | real |
| `entry.definition.model.transporters.rotors[].external_source` | string |
| `entry.definition.model.transporters.rotors[].host` | string |
| `entry.definition.model.transporters.rotors[].id` | string |
| `entry.definition.model.transporters.rotors[].turned_by` | string |
| `entry.definition.schema_version` | integer |
| `entry.execution.energy_check` | null |
| `entry.execution.energy_check.cap` | real |
| `entry.execution.energy_check.id` | string |
| `entry.execution.energy_check.other` | object (empty) |
| `entry.execution.material_tolerance_fmol` | null, real |
| `entry.host_patch` | null |
| `entry.host_patch.change` | string |
| `entry.host_patch.id` | string |
| `entry.host_patch.sha256` | string |
| `entry.ids.kinds[]` | list (empty), string |
| `entry.ids.laws[]` | list (empty), string |
| `entry.ids.model` | string |
| `entry.ids.operators[]` | list (empty) |
| `entry.ids.solver` | string |
| `entry.inputs.end_s` | real |
| `entry.inputs.ion` | null |
| `entry.inputs.ion.held` | boolean |
| `entry.inputs.ion.start_mM.N` | real |
| `entry.inputs.ion.start_mM.P` | real |
| `entry.inputs.ion.valence` | integer, real |
| `entry.inputs.ion.volumes_pL` | null |
| `entry.inputs.ion.volumes_pL.N` | real |
| `entry.inputs.ion.volumes_pL.P` | real |
| `entry.inputs.lock[][]` | integer, real |
| `entry.inputs.membrane` | null |
| `entry.inputs.membrane.capacitance_pF` | real |
| `entry.inputs.membrane.start_voltage_mV` | real |
| `entry.inputs.population` | null |
| `entry.inputs.population.capacity_fmol_s` | real |
| `entry.inputs.population.load_share` | real |
| `entry.inputs.population.slip` | null |
| `entry.inputs.population.steps_per_turn` | integer |
| `entry.inputs.population.voltage_share` | real |
| `entry.inputs.register.drive_kBT` | real |
| `entry.inputs.register.drive_share` | real |
| `entry.inputs.register.lanes` | integer |
| `entry.inputs.register.load_kBT` | real |
| `entry.inputs.register.load_share` | real |
| `entry.inputs.register.rate_per_s` | real |
| `entry.inputs.register.states` | integer |
| `entry.inputs.rotor.count` | integer |
| `entry.inputs.rotor.drag.per` | string |
| `entry.inputs.rotor.drag.value` | real |
| `entry.inputs.rotor.turned` | boolean |
| `entry.inputs.step_s` | null, real |
| `entry.inputs.temperature_K` | real |
| `entry.inputs.torque_pN_nm[][]` | real |
| `entry.lanes` | object (empty) |
| `entry.lanes.final[]` | integer |
| `entry.lanes.forward[]` | integer |
| `entry.lanes.heat[]` | real |
| `entry.lanes.reservoir_work[]` | real |
| `entry.lanes.reverse[]` | integer |
| `entry.lanes.start[]` | integer |
| `entry.lanes.supplied_drive_hi[]` | integer |
| `entry.lanes.supplied_drive_lo[]` | integer |
| `entry.lanes.supplied_load_hi[]` | integer |
| `entry.lanes.supplied_load_lo[]` | integer |
| `entry.plant` | null, string |
| `entry.refusal` | null |
| `entry.refusal.kind` | string |
| `entry.refusal.message` | string |
| `entry.refusal.time_s` | null, real |
| `entry.restart` | null |
| `entry.restart.step_index` | integer |
| `entry.restart.through` | string |
| `entry.restart.time_s` | real |
| `entry.seed` | integer, null |
| `entry.series` | object (empty) |
| `entry.series.V_PN[]` | real |
| `entry.series.drag_heat[]` | real |
| `entry.series.external_work[]` | real |
| `entry.series.forward[]` | real |
| `entry.series.kinetic_heat[]` | real |
| `entry.series.n_N[]` | real |
| `entry.series.n_P[]` | real |
| `entry.series.omega[]` | real |
| `entry.series.population_work[]` | real |
| `entry.series.reverse[]` | real |
| `entry.series.theta[]` | real |
| `entry.source.blas_threads` | integer |
| `entry.source.checkout_dirty` | boolean |
| `entry.source.engine_revision` | string |
| `entry.source.jax` | string |
| `entry.source.machine` | string |
| `entry.source.numpy` | string |
| `entry.source.python` | string |
| `entry.source.scipy` | string |
| `entry.source.snapshot` | string |
| `entry.source.snapshot_patch_sha256` | string |
| `entry.status` | string |
| `entry.step_s` | null, real |
| `entry.steps` | integer, null |
| `entry.t[]` | list (empty), real |
| `entry.variant` | null, string |
| `entry.world` | string |
| `extra.closures[].checked` | boolean |
| `extra.closures[].holds` | boolean |
| `extra.closures[].max_abs_residual_kT` | real |
| `extra.closures[].observations_censored` | integer |
| `extra.closures[].reads` | string |
| `extra.closures[].refused` | null |
| `extra.closures[].tolerance_rtol` | real |
| `extra.diagnostics` | object (empty) |
| `extra.diagnostics.max_balance_error_fmol` | real |
| `extra.diagnostics.max_capacitor_charge_error_C` | real |
| `extra.diagnostics.max_electrode_charge_error_C` | real |
| `extra.diagnostics.max_electrode_work_error_pJ` | real |
| `extra.diagnostics.max_energy_balance_error_pJ` | real |
| `extra.diagnostics.max_energy_balance_relative` | real |
| `extra.diagnostics.max_extracellular_balance_error_fmol` | real |
| `extra.diagnostics.max_global_balance_error_fmol` | real |
| `extra.diagnostics.max_global_charge_bound_ratio` | real |
| `extra.diagnostics.max_global_charge_error_C` | real |
| `extra.diagnostics.max_held_step_energy_ratio` | real |
| `extra.diagnostics.max_integration_error_relative` | real |
| `extra.diagnostics.max_metabolic_work_error_pJ` | real |
| `extra.diagnostics.max_reservoir_work_error_pJ` | real |
| `extra.diagnostics.max_rotor_energy_error_pJ` | real |
| `extra.diagnostics.max_rotor_turns_error_rad` | real |
| `extra.diagnostics.max_step_doubled_energy_ratio` | real |
| `extra.refusal.failed_step` | integer |
| `extra.refusal.name` | null, string |
| `extra.refusal.named` | boolean |
| `extra.refusal.raised` | null, string |
| `extra.refusal.raised_message` | string |
| `extra.runtime.cpu_affinity[]` | integer |
| `extra.runtime.jax_enable_x64` | boolean |
| `extra.runtime.jax_platforms` | string |
| `extra.runtime.jaxlib` | string |
| `extra.seconds` | real |
| `extra.statuses[]` | string |
| `job.arm` | integer |
| `job.block.compare_s[]` | real |
| `job.block.end_s` | real |
| `job.block.execution.material_tolerance_fmol` | real |
| `job.block.ion` | null |
| `job.block.ion.held` | boolean |
| `job.block.ion.start_mM.N` | real |
| `job.block.ion.start_mM.P` | real |
| `job.block.ion.valence` | integer |
| `job.block.ion.volumes_pL` | null |
| `job.block.ion.volumes_pL.N` | real |
| `job.block.ion.volumes_pL.P` | real |
| `job.block.lock[][]` | integer, real |
| `job.block.membrane` | null |
| `job.block.membrane.capacitance_pF` | real |
| `job.block.membrane.start_voltage_mV` | real |
| `job.block.outputs_s[]` | real |
| `job.block.population` | null |
| `job.block.population.capacity_fmol_s` | real |
| `job.block.population.load_share` | real |
| `job.block.population.slip` | null |
| `job.block.population.steps_per_turn` | integer |
| `job.block.population.voltage_share` | real |
| `job.block.register.drive_kBT` | real |
| `job.block.register.drive_share` | real |
| `job.block.register.lanes` | integer |
| `job.block.register.load_kBT` | real |
| `job.block.register.load_share` | real |
| `job.block.register.rate_per_s` | real |
| `job.block.register.states` | integer |
| `job.block.rotor.count` | integer |
| `job.block.rotor.drag.per` | string |
| `job.block.rotor.drag.value` | real |
| `job.block.rotor.turned` | boolean |
| `job.block.temperature_K` | real |
| `job.block.torque_pN_nm[][]` | real |
| `job.energy_check` | null |
| `job.energy_check.cap` | real |
| `job.kind` | string |
| `job.plant` | null, string |
| `job.registered` | boolean |
| `job.role` | string |
| `job.run` | string |
| `job.seed` | integer, null |
| `job.step_s` | null, real |
| `job.submitted[][]` | real, string |
| `job.submitted[][][]` | integer, string |
| `job.time_limit_step` | integer |
| `job.variant` | null, string |
| `job.world` | string |
| `kind` | string |
| `run` | string |
