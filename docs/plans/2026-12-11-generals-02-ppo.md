# Generals 1v1 • 02 • From private observations to the first trained checkpoint

[Roadmap](2026-12-11-generals-00-roadmap.md) · [Arena](2026-12-11-generals-01-arena.md) · [Next batch](2026-12-11-generals-03-average-joe.md)

**First review point is G3.1.** Build G2 on synthetic and short simulated fixtures. Training and spending are separate decisions. All commands target the future `generals-1v1` repository. Test files named in acceptance lines are part of the proposed work.

| Quantity | Definition |
|---|---|
| Environment tick | Both seats make one simultaneous decision. T ticks × B environments yield 2 × T × B player records before masking. |
| Update | Collect once under frozen parameters, compute advantages, optimize for the configured epochs, then discard the rollout. |
| Termination | A capture has rewards +1 and −1. Unfinished ticks have zero reward. At an artificial training time limit bootstrap from the final view and cut history. For evaluation a timeout scores half. |
| Working budget | CPU smoke uses 4 environments × 32 ticks × 4 updates. Pilot uses 64 × 128 × 122 = 999,424 ticks per arm. All larger runs require measured throughput and a fixed ceiling. |

## G2 • A minimal learner that can be audited

### G2.1 — Maintain separate fog memories for every seat

Summary: Turn legal observation history into spatial features that survive rollout cuts and clear on episode resets.
- **Category:** model inputs · **Size:** M (60–90 min) · **Depends on:** G1.3, G1.4
- **Problem:** A feed-forward frame loses the general as soon as it disappears under fog.
- **Change:** In `g1v1/features.py` implement a pure `encode(view, memory)` that returns features and the next memory. Normalize army counts, distinguish unknown from seen-empty, keep last observed structures, enemy general, last seen army and age, public counts and production phase. Include true board bounds. Clear disproved information on revisits. Use per-environment, per-seat memory with selective reset. Version plane order, units and normalization. Ensure the bootstrap value read does not advance the carried memory twice.
- **`done_when`:** `uv run pytest -q tests/test_features.py tests/test_privacy.py` passes reveal-hide-revisit, simultaneous trade, only-one-lane reset, opposing seats, rectangular padding and split-versus-continuous rollout cases.

### G2.2 — Build a small spatial policy and value baseline

Summary: Produce a masked distribution over full moves, half-moves and pass plus one value from the acting player’s perspective.
- **Category:** learner · **Size:** M (75–105 min) · **Depends on:** G1.2, G2.1
- **Problem:** A dense 257-output board head cannot transfer cleanly to large variable maps.
- **Change:** In `g1v1/policy.py` implement JAX initialization and forward functions for a two-block 32-channel residual CNN on 24×24. Use a 1×1 convolution for eight move logits per cell, masked pooling for the single pass and tanh value heads, and a smaller width for smoke tests. Flatten in G1.2 order. Apply masks before sampling, entropy and likelihood evaluation. Use a declared deterministic tie rule for greedy evaluation. Save sampled indices and behavior log probabilities. Expose an adapter for G1.5.
- **`done_when`:** `uv run pytest -q tests/test_policy.py tests/test_privacy.py` verifies 4,609 logits, finite gradients, exact pass-only probability one, zero illegal mass, greedy repeatability, sample/log-probability agreement and invariant logits for equivalent hidden histories.

### G2.3 — Collect both players in a batched JAX rollout

Summary: Gather on-policy trajectories in memory and keep games alive across updates.
- **Category:** collection · **Size:** M (80–110 min) · **Depends on:** G2.2, G1.5
- **Problem:** The existing AlphaZero actor stores terminal search targets. PPO needs behavior likelihoods, values and consecutive observations.
- **Change:** In `g1v1/rollout.py` use `vmap` across boards and `lax.scan` through time. Calculate both policies before a single joint step. Keep arrays in [time, environment, seat, …] order. Store features, mask, sampled index, old log probability, value, reward, termination, truncation and final pre-reset bootstrap value where needed. Carry unfinished boards, memories, map-pool cursor and independent keys forward. Selectively replace completed boards from a seeded, bounded training pool. Keep full engine snapshots out of model inputs and training rows.
- **`done_when`:** `uv run pytest -q tests/test_rollout.py` matches a scalar fixture tick by tick across two cuts, including one capture, one timeout and one continuing lane. A 4×32 rollout accounts for 128 ticks and 256 seat records. Terminal rewards sum to zero.

### G2.4 — Prove generalized advantage estimation at every boundary

Summary: Compute per-seat returns with the correct bootstrap at captures, time limits and rollout cuts.
- **Category:** learning math · **Size:** S (40–60 min) · **Depends on:** G2.3
- **Problem:** A reset board can silently determine the value of the previous game. Alternating a sign each tick would invert one player’s returns.
- **Change:** Implement a backward scan in `g1v1/gae.py`. Set δ = reward + γ × (1 − terminated) × next_value − value. Accumulate A = δ + γλ × (1 − done) × next_A, where done means capture or training timeout. For timeout use the post-step, pre-reset view. For an open rollout tail bootstrap from the continuing state with zero advantage beyond the batch. Compute targets A + value before normalizing advantages. Stop gradients through targets. Start γ = 1, λ = 0.9. Compare against a transparent scalar calculation for both players.
- **`done_when`:** `uv run pytest -q tests/test_gae.py` agrees within 1e-6 for hand-calculated examples. A timeout at value 0.2 with final value 0.7 and reward zero gives δ = 0.5 even when the reset value is −1.

### G2.5 — Implement clipped PPO and report optimizer health

Summary: Optimize the current batch with reproducible shuffling and expose the failure modes of the first update.
- **Category:** learner · **Size:** M (75–105 min) · **Depends on:** G2.4
- **Problem:** A decreasing loss alone cannot show that the sampled actions are being reinforced correctly.
- **Change:** Add `g1v1/ppo.py`. Compute the exponential new-to-old log likelihood ratio, minimum of clipped and unclipped surrogates, value MSE with weight 0.5, and a legal-action entropy bonus. Start with Adam at 1e-4, clip radius 0.2, entropy coefficient 0.05, global gradient cap 0.267 and one epoch. Shuffle without replacement. Handle incomplete minibatches with weights. Report measured approximate KL, clipping fraction, gradient norm, entropy, explained variance and valid rows. Reject nonfinite loss or updates before committing state. Keep all rows initially.
- **`done_when`:** `uv run pytest -q tests/test_ppo.py` verifies ratio one at identical weights, clipping for both advantage signs, increased probability on a rewarded fixture, a stable zero-variance batch and rejection of injected NaNs without parameter mutation.

### G2.6 — Make a checkpoint resume the actual next update

Summary: Use Cartridge2’s immutable objects and atomic pointers to save enough state to reproduce an interrupted run.
- **Category:** durability · **Size:** M (75–110 min) · **Depends on:** G0.3, G0.4, G2.5
- **Problem:** Reinitializing optimizer moments, boards or RNG streams on resume creates a different experiment.
- **Change:** In `g1v1/checkpoint.py` serialize named arrays without pickle and store their layout and SHA-256 in a canonical manifest. Save parameters, optimizer, step, policy version, counters, board and memory carry, random keys, map-pool contents or regeneration recipe and cursor. Reserve optional schedule, curriculum, EMA and league fields. Use migrated `create_or_verify`, `directory_lock` and `atomic_replace`. Only advance `latest` after validating every blob. Require explicit warm-start into a new run when contracts differ. A policy-only artifact cannot satisfy resume.
- **`done_when`:** `uv run pytest -q tests/test_resume.py` matches four continuous deterministic CPU updates with two plus restore plus two, including next actions and optimizer leaves. Torn writes, wrong shape, changed config and corrupt bytes leave the previous pointer intact.

### G2.7 — Package a bounded train and evaluation CLI

Summary: Expose reproducible training, resume and checkpoint-versus-Frontier evaluation through one interface.
- **Category:** runner · **Size:** M (75–110 min) · **Depends on:** G1.6, G2.6
- **Problem:** An interactive notebook cannot enforce a tick budget, compare checkpoints or recover a run reliably.
- **Change:** Add `g1v1/__main__.py` with `train`, `resume`, `evaluate` and `inspect`. Ship `configs/smoke.toml` with seed 44, 4×32×4, 17×17 boards padded to 24, distance 2–6, 128-tick training cap, 16 channels, minibatch 64, checkpoint every two updates and CPU default. Use the migrated supervisor with a 15-minute outer timeout for smoke. Record compile time separately, block on device completion when timing, write structured per-update metrics, checkpoint hashes, tick and finished-game counts. Reject accidental reuse of an existing output directory. Make dry-run resolve config and print resource ceilings without training.
- **`done_when`:** `uv run pytest -q tests/test_cli.py && uv run python -m g1v1 train --config configs/smoke.toml --dry-run` exits 0, reports 512 ticks and 1,024 seat records, starts no worker and writes no checkpoint.

## G3 • First runs and decisions about scale

### G3.1 — Demonstrate a complete CPU run and inspect a game

Summary: Produce the first resumable checkpoint and a paired evaluation against Frontier with no strength claim.
- **Category:** local experiment · **Size:** S (30–45 min plus run) · **Depends on:** G2.7
- **Problem:** Passing math tests leaves collection, checkpoint selection and evaluation wiring unverified.
- **Change:** When execution is requested, run `uv run python -m g1v1 train --config configs/smoke.toml --out runs/smoke-44`. Invoke `uv run python -m g1v1 evaluate --run runs/smoke-44 --checkpoint latest --opponent frontier --maps 4 --seed 21000 --ticks 512`. Replay one decision from its player-only trace. Restore update two in a separate directory and compare the next two updates. Put counts, runtime, parameter deltas, observed KL, terminal rewards and all eight results in `reports/smoke.md`. Keep model blobs outside Git. If no games end by capture, explicitly report that sparse learning remains unproven.
- **`done_when`:** Both commands exit 0 within their limits. The report identifies the evaluated digest, four finite updates, nonzero parameter change, 512 training ticks, a matching restart and four complete seat pairs with zero invalid decisions.

### G3.2 — Measure end-to-end cost and set explicit stop limits

Summary: Determine how many simulated ticks the actual learner can afford before scheduling a large run.
- **Category:** profiling · **Size:** M (45–75 min plus measured runs) · **Depends on:** G3.1
- **Problem:** Simulator-only throughput omits policy inference, gradients, resets, compilation and evaluation.
- **Change:** Implement `g1v1/profile.py` with a CPU default and explicit accelerator selection. Warm up, synchronize and time collection, optimization, checkpointing and evaluation separately. Measure at least five timed updates at two feasible batch sizes. Record peak memory, hardware, precision, compilation overhead, captures per million ticks and effective decision rate. Estimate cost as device-hours × actual rate × device count including all arms, seeds and evaluations. Record a tick ceiling, wall deadline, GPU count and monetary ceiling per requested experiment. A missing rate must leave paid runs disabled.
- **`done_when`:** `uv run pytest -q tests/test_budget.py` rejects missing or exceeded limits. `reports/pilot-budget.md` gives observed hardware-specific throughput, a feasible batch, uncertainty range and a go/hold recommendation. No rented resources are created by profiling tests.

### G3.3 — Compare close and distant starts under the same budget

Summary: Test whether extra capture opportunities translate into better play on unseen distant maps.
- **Category:** controlled experiment · **Size:** M (60–90 min plus training) · **Depends on:** G3.2 and an allocated run budget
- **Problem:** Frontier’s shorter games at close range do not prove the learned policy will generalize.
- **Change:** Freeze two configs with shared initialization seed 44, optimizer, map terrain, 17–23 side lengths, 2,048-tick timeout, one update per rollout and equal tick limits. Vary only starting distance, 2–6 versus 17–28. Use 64×128×122 each or record an equal, smaller feasible budget before launch. At start, halfway and end, evaluate both against the same frozen random and Frontier players on the same 64 fresh dev maps per distance band, swapping seats. Record captures per million ticks, per-opponent points, uncertainty, wall time and legality. Stop on nonfinite metrics, any leakage or invalid actions. If neither arm records a capture, inspect short-range tactical fixtures before further spending.
- **`done_when`:** `reports/spawn-pilot.md` links both config and checkpoint hashes, includes the four dev matchup cells per checkpoint, compares absolute scores and paired changes, and records advance, repeat or repair. A single training seed is labeled exploratory.

### G3.4 — Earn a repeatable win against frozen Frontier

Summary: Establish a first strength milestone using new map pairs and distinguish it from a successful training run.
- **Category:** strength review · **Size:** M (45–75 min plus runs) · **Depends on:** G1.7, G3.3
- **Problem:** Selecting the best seed on reused benchmark maps can make weak policies look competitive.
- **Change:** Confirm a promising pilot with seeds 44, 45 and 46 at a fixed, budgeted tier up to 10M ticks per seed, reporting all three. Select one candidate using development results only. Freeze its hash and greedy inference settings before one 200-map promotion set of full-distance games against frozen Frontier at 2,048 ticks. Use G1.6. Require a 95% map-bootstrap lower endpoint above 0.50, zero invalids and ≤20% timeouts. Archive the loss sample and comparison to earlier checkpoints. If this fails, allow smaller reference-design experiments and defer broad scaling. Never retune on those 200 maps.
- **`done_when`:** `reports/frontier-gate.md` documents the predetermined selection rule, three seed outcomes, 400 valid games and the pass/hold verdict, or records a budget or evidence shortfall as pending. Only a measured pass earns the Frontier milestone.
