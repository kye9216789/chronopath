# Phase 7 offline validation

## CP-25 Closed-loop forward dynamics

```sh
cargo build --locked --example replay
python3 -B -W error validation/closed_loop.py
```

The standard-library experiment consumes the actual 4- and 16-stage
rest-to-rest Rust barrier profiles in PHASE4.md. It reconstructs elapsed
stage times from endpoint speeds and integrates s with constant u.
At knots the controller uses the following stage. After T it commands
the final pose at rest for 0.5 s. Independent nominal inverse dynamics
matched all 660 Rust torque samples within 5.33e-15 N m. The 4-stage
plan exceeds the elbow limit by .00239929 N m between nodes.

Starting exactly on the reference, every 1 or 4 ms compute torque from
the nominal mass matrix, velocity products and gravity at the measured
state with reference acceleration plus 2ω velocity and ω² position
feedback (ω=25 or 8 s⁻¹). Clip to ±(22,4) N m and hold. The simulated
plant solves the coupled 2×2 forward dynamics at every RK4 substage.
Compare one and four integration steps per control tick, shortening only
the final tick. The load scenario increases link 2 mass from 1.2 to
1.32 kg only. The limited scenario instead clips at ±(19,3.5) N m.

validation/closed_loop.txt contains all 32 runs. Peak absolute joint
errors are rad and rad/s. Excesses are above 2 rad/s, 3 rad/s² and
the two torque limits (N m before clipping). Applied torque stays
within limits. Saturation counts seconds with either channel clipped,
including the hold. Settle time is the first sampled time at or after
T from which both errors stay within .001 rad and .01 rad/s for the
rest of the run with at least .05 s observed. These are experimental
criteria. Sampled peaks include both sides of torque switches.

| stages | T planned s | tick ms | peak rad | peak rad/s | saturation s | acceleration excess rad/s² | settle s |
|---|---:|---:|---:|---:|---:|---:|---:|
|4|1.466760|4|.001678|.01529|.176|.001332|1.467|
|4|1.466760|1|.000397|.00433|.138|0|1.467|
|16|1.405984|4|.0000724|.00638|.028|.03228|1.406|
|16|1.405984|1|.0000159|.000233|.003|.000375|1.406|

Table uses nominal gains and four RK4 steps per tick. The largest
change in terminal position error across integration refinements was
below 6e-9 rad. The weaker controller at 16 stages and 1 ms peaked
at .000138 rad. Load and limited cases did not settle. Worst observed
errors reached 1.657 rad and 5.008 rad/s, with speed and acceleration
excesses 3.008 rad/s and 62.781 rad/s². Peak requested excess reached
969.914 N m on the shoulder and 40.289 N m on the elbow. Such commands
indicate controller failure under saturation. No hardware was actuated.
These samples give no continuous guarantee or evidence about real
tracking, friction, contact, actuator bandwidth or unmodeled delays.
