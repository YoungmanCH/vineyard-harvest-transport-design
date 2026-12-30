# Equations of the paper and where they are implemented

The mathematical model of the paper (section "Mathematical model") is implemented in the files of this folder.
The entry point is `model.py`; it takes a table prepared by `geo` and returns the completion time `T`, the maximum crate dwell time `S` and the required number of machines `R*`.
The break-even rental fee is computed in `fee.py`. The model contains no coefficients fitted to the simulation results.

```python
import sys; sys.path.insert(0, "model")
import pandas as pd, model as M

d = M.geo(pd.DataFrame([dict(W=100., H=100., training="vsp", spacing=2.5, yield_x=1., rate=3.5, way="mech", crate="kg20",
                             N=8, R=3, depot="corner", kappa=2, speed=.5, mech_s=20., walk=0., u=.1, body="")]))
T, f, Th, Tm, w, b = M.model(d, parts=True)   # seconds; T[0] / 3600 = 23.69 h
S = M.dwell(d, (T, f, Th, Tm, w, b))          # seconds
R = M.need(d)                                 # machines
```

`figures/fig_balance.py` reproduces, with these functions, the worked example of Eq. (1) given in the text of the paper (the times at which crates are placed and arrive at the collection depot when the machines are sufficient and when they are insufficient).

| File | Contents |
|---|---|
| `model.py` | Entry point: `geo`, `model`, `dwell`, `inside`, `need` |
| `human.py` | Human side: time to move between rows, waiting near the end, time to carry the last crate |
| `machine.py` | Machine side: crates placed in the row (arrival times, dwell time) and crates handed to a machine (balance of machine time, waiting time) |
| `fee.py` | Required number for a list of designs and break-even rental fee, with the cost definition of `pick6.py` |
| `screen.py` | Narrowing the candidates for the required number with the model and settling the number with the simulation |
| `validate.py` | Scoring of Experiment 1 (the model against the simulation records of the 72 validation fields made by `run_validation.py`) |
| `baseline_compare.py` | The three equations compared with the proposed model in Experiment 1 (capacity calculation, finite-source queue, conference-paper equation) and their scoring against the same records |
| `drop_gap.py` | Accuracy of the model when the distance between crates, g, is set to 0 (analysis added after the validation; needs the output of `validate.py score`) |
| `fitted.py` | Earlier version of the model with four fitted coefficients. It supplies the parts shared with `model.py` (field geometry, constants, dwell-time estimates of the other means of transport) |

## The numbered equation and the main quantities

The paper has one numbered equation, Eq. (1), the recurrence for the time t_d(c) at which crate c arrives at the collection depot. The other quantities are given in the text without a number and are referred to here by name.
The comments in the code were written for an earlier version of the manuscript with six numbered equations and still use those numbers; the column "Number in code comments" gives the correspondence.
Line numbers refer to the files in this folder.

| Quantity | In the paper | Number in code comments | File and function | Lines | Notes |
|---|---|---|---|---|---|
| Arrival time of crate c at the collection depot, t_d(c) | Eq. (1) | (2) | `machine.py` `haul` | 48–67 | `soon` (line 64) is the first term (crate availability) and `late` (line 65) the second term (transport capacity). c is divided into 96 intervals (`NC`, line 45). Called from `model.py` `model`, lines 36–41 |
| Harvest completion time, T = t_d(1) | Text, with Eq. (1) | (3) | `machine.py` `haul` (first returned value); `model.py` `model` | 67–69; 36–42 | The loop ends at the centre of the last interval, so the last crate (c = 1) is added in lines 67–68: T is not earlier than its first term in Eq. (1). For the means of transport to which Eq. (1) is not applied, T is T_h plus the time to carry the last crate (`model.py` line 42) |
| Load ratio, ρ = N b/(R a) | Text | (1) | `model.py` `model` | 27–31 (a); 44 (b) | b, the value at the mean distance D to the collection depot, is the sixth value returned with `parts=True`. a is formed inside `model` and is not returned; ρ is formed where it is used, as in `curve` of `figures/fig_balance.py` |
| Maximum crate dwell time, S = max_c[t_d(c) − t_p(c)] + k b̄ | Text | (4) | `machine.py` `mech_dwell`; `model.py` `dwell` | 224–226; 51–65 | `dwell(d, out, spread=False)` is the expression as written. `dwell(d, out)` is the value compared with the upper limit (see the table of the steps below) |
| Required number of machines, R* | Text | (5) | `model.py` `need` | 73–78 | Tries 1 to 20 machines. For crates handed to a machine the limit on t_w (`wmax`) is also applied. `fee.py` `need_table` (lines 40–48) applies it to a list of designs. The level of R* obtained with the model is the starting level of the search for the required number in the simulation (`screen.py`: `window`, lines 29–31, gives the level and the adjacent levels, and `settle`, lines 34–42, the stepwise evaluation) |
| Break-even rental fee, φ* = w (H_0 − H_1)/(R* T_1) | Text | (6) | `fee.py` `fee_of`, `break_even` | 13–15; 51–62 | Costs are those of `pick6.cost` in the rental form (`fee.py` `options`, lines 30–37). When several designs use robots, the largest value is kept (line 61) |

## Quantities entering the equation

These expressions appear, without a number, in the section "Quantities entering the equation" of the paper.

| Quantity | File and function | Lines | Notes |
|---|---|---|---|
| Time to fill one crate, τ | `model.py` `model` | 27 | ω and ω0 are the columns `om` and `om0` made by `geo` (`fitted.py` line 25); u0 is `U0` (`fitted.py` line 8). The argument `m` (mean picking speed of the crew actually drawn, 1 by default) is used only to compare with a simulation run |
| Time for the pickers to fill all crates, T_h = C a/N + t_r + t_e | `model.py` `model`; `human.py` `extra` | 35; 35–43 | `extra` returns t_r + t_e and, separately, the time to carry the last crate, which is added to T at `model.py` line 42 |
| Machine time per crate, b(c) | `machine.py` `haul` | 64–66 | D(c) is `dist` (lines 60–63); g is `gap` (lines 31–41). The value at the mean distance D, used for the load ratio ρ, is `model.py` line 44 |
| Machine time per crate when crates are handed to a machine, b_h, m and π | `machine.py` `trip` | 82–91 | `p` is π, `m` is m, the second returned value divided by `m` is b_h. The balance with R a/N, the delay and the share f are in `kernel` (lines 94–115) |

## Steps of the calculation described in the text

| Text of the paper | File and function | Lines |
|---|---|---|
| Number of crates C, mean distance D = (A + L)/2 and A (0.5-ha bands when the depot is relocated) | `fitted.py` `geo` | 20, 22–23 |
| Time a picker spends per crate, a, for each means of transport (table of the time per crate): self-transport and hand cart; following robot without the mechanism; following robot with the mechanism (n_g); operator-driven cart (distance d is the column `dc`, `fitted.py` `geo` line 27); crates left in the row (τ + t_h) | `model.py` `model` | 28; 29; 30; 31; 27 |
| a = τ + t_h + f t_w + (1 − f) h_s for crates handed to a machine, "obtained by iteration" | `machine.py` `kernel` | 104–114 (20 iterations; the delay is solved by bisection, 30 steps, lines 107–108) |
| b_h ≤ R a/N: pickers do not wait; otherwise the delay at which the two are equal; if the delay reaches h_s, f = (R a/N)/b_h | `machine.py` `kernel` | 105–113 |
| t_w also allows for the variation in the times at which crates become full and for queueing in a finite-source queue; the largest value is used | `machine.py` `kernel_fl` (variation), `kernel3` (larger of the two), `share` (finite-source queue), `hand` (larger of the result and the queue) | 146–164; 167–170; 210–221; 205–206 |
| The balance is solved for each distance to the depot and averaged over the field (12 × 8 points) | `machine.py` `nodes`, `hand` | 173–183; 201–204 |
| t_r = (W + N s/2)/u + 0.7 t_a, t_a = (N s/3 + L/3)/u, zero for one picker | `human.py` `extra`, `HELPS` | 39–40; 9 |
| t_e, expected value of a process that keeps only the rule by which pickers help one another; the factor 0.7 comes from the same process | `human.py` `sharing`, `kappa` | 12–25; 28–32 (300 runs, fixed seed) |
| T is T_h plus the time to carry the last crate (self-transport, hand cart, following robot without the mechanism, crates handed to a machine) | `human.py` `extra`; `model.py` `model` | 41–42; 42 |
| D(c): position across the block plus L/2 for a corner depot; from the position of the depot at the time of transport when it is relocated | `machine.py` `haul` (`dist`) | 60–63 |
| g: part across the block min((N + 1) s′, W)/3 plus the part along the rows from a normal distribution set by c_v; g = q ω for one picker | `machine.py` `gap`, `along` | 31–41; 20–28 |
| Eq. (1) for the operator-driven cart (R = 1, g = 0, t_m replaced by t_h) and the following robot with the mechanism (R = N, g = 0) | `model.py` `model` | 36–41 |
| Eq. (1) is evaluated in sequence from the first interval, with an initial value of 0 and c divided into 96 intervals, each represented by its centre; the last crate (c = 1) is then added | `machine.py` `NC`, `haul` | 45; 59 |
| S compared with the upper limit: T_h/(1 + 2 c_v η/√N), and the part of g along the rows set to L/3 (overhead trellis that can be crossed) or 2L/3 (otherwise) for two or more pickers | `model.py` `dwell`, `ZD` | 61–64; 17 |
| S of the other means of transport (travel time to the depot, time to fill the load, T − T_h) | `fitted.py` `dwell`, `slowest` | 76–81; 69–73 |
| The completion time is multiplied by 1 + 2 c_v/√N before it is compared with the deadline when designs are chosen with the model (c_v = 0.1) | `fee.py` `options`, `Z` | 35; 10 |
| Range of applicability: the number of pickers does not exceed the number of rows harvested (row sides for the hedgerow) | `model.py` `inside` | 68–70 |
| Narrowing the candidates for the required number to the level given by the model and the adjacent levels, and starting from the level given by the model and evaluating adjacent levels in turn | `screen.py` `window`, `settle` | 29–31; 34–42 |

`model.model` calls the earlier version in `fitted.py` only when `kind` is not `"D"`.
The three equations compared with the proposed model in the paper (capacity calculation, finite-source queue, conference-paper equation) are not part of the model; they are computed and scored in `baseline_compare.py`, which needs the per-run simulation records of Experiment 1 (see `README.md`).
