# Fixed state-space scaling protocol (v4)

The primary experiment changes only the Othello board/input/action dimensions.
Search budget, model capacity, optimizer, update budget and saturation measurement
are fixed across 4x4, 6x6 and 8x8.

## Primary outcome

The primary saturation cost is cumulative raw self-play positions.  Generation,
optimizer updates, neural-network leaf evaluations and wall-clock timings are
stored as secondary outcomes in `metrics.jsonl`.

The first evaluation in the qualifying five-evaluation window is the saturation
onset used for the primary cost.  The fifth is stored separately as the
confirmation generation, which is the earliest time an online stopping rule
could have detected that onset.

### Fixed-anchor retrospective evaluation

`analyze_latest_vs_history.py` complements the rolling online comparison by
holding one completed checkpoint fixed and evaluating it against every selected
historical checkpoint.  Every comparison uses the same 1,000 games, 200 MCTS
simulations, fixed opening seed, four random opening moves and 500
colour-swapped opening pairs.  Results are atomically persisted as JSON and CSV
after every opponent, so an interrupted analysis resumes without repeating
completed comparisons; a PNG is regenerated from the saved records.

The anchor-vs-itself point is excluded from inference.  An onset is reported
only when five consecutive historical checkpoints have 95% anchor-score
confidence intervals wholly inside 45%-55%; the fifth is stored as the
confirmation generation.  This is retrospective and secondary to the rolling
online measure.

## Fixed defaults

- residual trunk: 512 channels, 4 blocks
- MCTS: 200 simulations per move
- self-play: 25,000 raw positions per generation
- training: 1,000 updates, batch size 512, SGD with momentum 0.9
- active replay: one global 1,000,000-position sliding window
- requested stop generation: any positive multiple of 5; it may be extended on resume
- LR milestones: absolute 56k, 172k and 284k cumulative updates, never rescaled by the stop generation
- evaluation: optionally online or post-hoc; every 5 generations, current vs 10 generations prior, 1,000 games
  (500 common-opening, colour-swapped pairs), temperature 0
- saturation: the 95% score confidence interval must lie inside 45%-55% for
  five consecutive evaluations, and the known standard-start outcome must
  match for the same five evaluations

The confidence interval treats each colour-swapped opening pair as one cluster,
not as two independent games.  All seeded random streams and deterministic
PyTorch algorithms are persisted so evaluation does not perturb training.

At each evaluation, the current model also plays both colours from the untouched
standard initial position.  The required outcomes are a second-player win for
4x4 and 6x6, and a draw for 8x8.  All five evaluations in a saturation window
must match the corresponding known outcome.  This gate rejects the fixed-v3
failure mode where locally equal but weak models were called saturated.  It is
still only a necessary diagnostic: reproducing the game-theoretic outcome
against itself does not prove perfect play or replace evaluation against an
independent solver/engine.

The numeric Dirichlet alpha is computed from one common rule:
`alpha = total_concentration / legal_action_count`.  Temperature is enabled for
the first half of the normalized game horizon.

## Repeated runs

Run one seed at a time with `AZ_SEED` set to each entry in `SEEDS`.
Each seed receives a distinct experiment directory, so runs cannot overwrite one
another.  A global process lock also rejects concurrent fixed-protocol training
on one machine so CPU/GPU contention cannot bias timing.  Do not alter other
protocol fields between seeds.

`AZ_NUM_ITERS` is an execution stop, not an immutable protocol field.  A run
stopped at generation 100 can be resumed with 200 and continues at 101 with the
same optimizer, scheduler, RNG and replay state.  Use a predeclared increment
(for example 100 generations) until the automatic saturation rule confirms all
runs.  The final common horizon `H` is the largest stop required by any
condition/seed; extend the shorter 4x4 and 6x6 runs to `H` before common-anchor
retrospective analysis.  `execution_limits.json` records every such request.

The learning protocol is `fixed-v4`; the non-semantic implementation tag
is `perf-v1`.  Both appear in the run directory name so pre-optimization and
optimized runs cannot be resumed into or overwrite one another.

## Build and run

`run_experiment.py` is the only training entry point for this study.  The
upstream-compatible `main.py` is not part of the fixed protocol.  In VS Code,
select `固定実験: 条件を選択して学習` from Run and Debug; its launch
configuration supplies the same environment variables shown below and runs the
protocol validator first.

`run_all_seeds.py` is a sequential orchestrator for one selected game/size. It
invokes `run_experiment.py` separately for seeds 42, 43 and 44, never in
parallel. Consequently each run retains the same seed-specific initialization,
global resource lock, checkpoint format and resume behavior as manual execution.

```powershell
python setup.py build_ext --inplace
$env:AZ_GAME='othello'
$env:AZ_SIZE='4'
$env:AZ_SEED='42'
$env:AZ_NUM_ITERS='100'
python run_experiment.py
```

## Persistence

Each run directory contains:

- `run_config.json`: immutable protocol, CPU/GPU/OpenMP/thread environment and code/native hashes
- `execution_limits.json`: requested stop generations and resume points
- `best.pth.tar`: atomically replaced full restart state every generation
- `checkpoint_N.pth.tar`: model-only historical snapshot every generation for 4x4 when dense persistence is enabled, otherwise every 5 generations
- `selfplay_archives/generation_N.npz`: every generated raw position; `used_count`
  identifies the fixed prefix admitted to training
- `metrics/iteration_N.json`: atomic per-generation metrics, including self-play,
  archive compression, training, evaluation, checkpoint and total wall time
- `metrics.jsonl`: rebuilt view of committed metric rows
- `evaluations/saturation.json`: restart-safe paired evaluation records

The active replay is reconstructed from archives on resume.  Archived history
does not enlarge the 1,000,000-position training window.

The in-memory replay is a contiguous `float32` ring with deque-equivalent
logical ordering.  Once per training phase, its active contents are copied to
the GPU; sampling and Othello D4 augmentation then use device indexing.  Loss
statistics are transferred back once after the phase.  Native terminal checks
and backpropagation retain the same game and MCTS equations while avoiding
redundant full-vector allocation and child-pointer searches.  These are
implementation optimizations only: sampling RNG order, MCTS count, architecture,
optimizer, update count, rewards and replay membership are unchanged.  The
manifest records these implementation flags and their source hashes.

At the full 1,000,000-position window, the replay/device snapshot is about
130 MiB for 4x4, 282 MiB for 6x6 and 496 MiB for 8x8.  This does not increase
archive storage.

The 19,020,803-parameter model uses about 73 MiB of weight data. A 400-generation
five-generation-grid run uses about 7-9 GB including archives. Dense 4x4
persistence uses about 30-32 GB per 400-generation run. For three dense 4x4
runs plus six regular 6x6/8x8 runs, estimate 132-150 GB and keep at least
160 GB free.

Scaling regression is withheld until all 4/6/8 by configured-seed runs have
confirmed saturation.  It then fits the three board-size seed means; seed
repeats quantify within-size variation and are not treated as additional
state-space levels.

The default horizontal axis, `log10(3^(N^2))`, is an explicit ternary board-
configuration upper bound, not a claim about the exact number of reachable
Othello states.  A sourced alternative can be supplied to `analyze_scaling.py`
with `--state-space-values`.

## Connect Four and Hex (`placement-v1`)

Standard Connect Four 7x6 and no-pie Hex 4x4/6x6/8x8 use the same numeric
fixed-v4 search, data, SGD, replay and paired-evaluation budgets listed above.
They also share one 19,020,290-parameter convolutional residual network. The
only game-specific parts are rules, board/action dimensions, policy readout and
rule-valid symmetry group. A separate hashed native module performs batched
MCTS without altering its equations or randomization policy.

These conditions test external validity across rule/topology families. They do
not turn state-space size into an isolated treatment: action count, branching,
horizon, reachability and connectivity structure still change. The categorical
three-seed saturation comparison is always valid. A complexity-axis scatter is
generated only from a user-supplied file containing one cited definition for
all conditions. See `CROSSGAME_PROTOCOL.md`.

## Mancala

Mancala is an external-validity test, not an additional point in the Othello
state-space regression.  Cross-game quantitative pooling is prohibited.

The pre-registered `mancala-v1` conditions are Kalah(4,4) and Kalah(6,4) under
the rules used by Irving, Donkers and Uiterwijk (2000): capture also takes the
last stone when the opposite pit is empty.  The validator replays both
published perfect games and requires the published first-player margins of +2
and +10, respectively.  Their published state-space complexities are
700,687,130 and 1.31e13.  Other pit counts, stone counts or capture variants
require a new protocol version.

It uses the same optimizer, update, replay, MCTS and evaluation budgets as
fixed-v4 Othello: 200 simulations, 25,000 raw positions/generation, 1,000 SGD
updates, batch 512, a one-million-position replay window and 1,000 paired
evaluation games.  Its different topology uses a four-block residual MLP of
width 1,536.  The size-dependent input and policy layers produce 19,328,005
parameters for Kalah(4,4) and 19,337,223 for Kalah(6,4), differing from the
Othello reference by +1.615% and +1.664%.  Counts are divided by each variant's
conserved total of 32 or 48 stones to remove an avoidable input-scale
confound.  No symmetry augmentation is used.
The `native-mcts-v2` implementation uses a separate Kalah C++ engine for board
transitions, MCTS, self-play and paired evaluation.  Up to 128 active games
share batched neural-network inference.  Search counts, PUCT, temperature,
Dirichlet noise, the raw-position prefix, targets, replay ordering and SGD
updates are unchanged.  Kalah extra turns are sign-aware in value backup.  A
pre-flight test compares the native and Python rules over random games and
checks deterministic native self-play/evaluation.  The Othello `fast_mcts`
module and fixed-v4 sources are not used or modified by this backend. Version
v2 also preserves the leading neural-network plane dimension when native Kalah
examples enter the isolated Mancala replay buffer; no learning rule changed.

Temperature is enabled for 16/24 moves, pre-registered by the shared rule of
50% of the 32/48 initial non-store stones rather than asserted to be half of a
strict maximum game length.  Checkpoints are stored every five generations.
Seeds 42, 43 and 44 for both sizes are all run to the common, pre-registered
maximum of generation 200.  A run that does not confirm by 200 is reported as
right-censored, not extended after inspecting its graph.

Online evaluation is fixed off for `mancala-v1`.  All three runs are trained
before outcome inspection, and the identical post-training analyzer is then
applied to every seed.  This prevents graph-dependent optional stopping.

A Mancala saturation window requires five consecutive evaluation points that
simultaneously satisfy the same two formal gates as Othello:

1. the paired-opening 95% CI for generation t versus t-10 lies wholly inside
   45%-55%;
2. same-model standard-start play matches the known first-player-win outcome.

The onset is aggregated within each size only when all three seeds confirm; otherwise all runs
and their censoring status are reported.  Generation t is also evaluated
against fixed generation 0 for 1,000 paired games, and its score rate and 95%
CI are retained as a continuous strength diagnostic.  This diagnostic has no
threshold and cannot make saturation pass or fail.  The formal gates support a
claim of a stable learned policy that reproduces the known winner; they do not
prove that the network learned an optimal policy.  Kalah(4,4) versus Kalah(6,4)
is a within-ruleset size comparison; neither is pooled numerically with the
Othello regression.  Earlier Adam, dropout-MLP
or different-capture-rule pilots are not comparable outcomes.
