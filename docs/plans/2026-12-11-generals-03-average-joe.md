# Generals 1v1 • 03 • Build a credible Average Joe reference

[Roadmap](2026-12-11-generals-00-roadmap.md) · [PPO](2026-12-11-generals-02-ppo.md) · [Challenger](2026-12-11-generals-04-challenge.md)

**Purpose.** Establish a baseline we understand well enough to improve. Use the [published configuration](https://github.com/strakam/AverageJoe/blob/5041e635dcf6c87b8b844cb2e244ad3e0abe40d7/configs/custom/L_7d_gae90.yaml), [network design](https://github.com/strakam/AverageJoe/blob/5041e635dcf6c87b8b844cb2e244ad3e0abe40d7/networks/transformer.py) and [trainer](https://github.com/strakam/AverageJoe/blob/5041e635dcf6c87b8b844cb2e244ad3e0abe40d7/train/ppo.py) as references. Implement independently in the new repo. The simulator has its own MIT license. Do not assume it covers the learner or weights.

| Profile | Purpose | Limits |
|---|---|---|
| `cnn` | Small G2 control | One global pass, scalar value, all rows |
| `history-small` | Measure useful design choices | Three layers, width 128, four heads, 3×3 patches and the G3 budget |
| `joe-design` | Document the large published settings | Seven layers, width 448, eight heads, 3× feed-forward expansion. No automatic full-scale launch. |

A training tick is a joint step. A player sample is one seat. Report both units, gradient steps and accelerator-hours. Track each departure from the source, including timeout handling, current simulator semantics, actual training scale and the inference rule.

## G4 • Reconstruct the reference architecture

### G4.1 — Turn the published recipe into an auditable configuration

Summary: Pin the specific Average Joe design and distinguish defaults, executed behavior and local changes.
- **Category:** research engineering · **Size:** M (60–90 min) · **Depends on:** G0.1, G3.1
- **Problem:** The YAML alone omits implementation choices that affect the outcome. Reproducing a smaller model does not identify the deployed player.
- **Change:** Create `configs/{history-small,joe-design}.toml` and `docs/recipe-diff.md`. For `strakam/AverageJoe@5041e635dcf6c87b8b844cb2e244ad3e0abe40d7`, map fields to `main.py`, `networks/common.py`, `networks/transformer.py`, `train/{rollout_selfplay,ppo,evaluations}.py` and `configs/custom/L_7d_gae90.yaml`. Record source, value, units, code usage and local override. Include 17–23 side lengths, pad 24, density 0.21, city count range (9,11), strength range (40,51), exact endpoint conventions, pool size 200,000 refreshed every 20 iterations, cap 2,048, seed 44 and minibatch 1,024. Flag obsolete JAX APIs, truncation and G1.1 trade settings. Make the large config inspect-only unless a new bounded run recipe is provided.
- **`done_when`:** `uv run pytest -q tests/test_reference_config.py` rejects unknown or unused fields, accidental large launches and incompatible schemas. The resolved reference table accounts for 262,144 ticks and 524,288 player samples per device per iteration.

### G4.2 — Encode the reference memory and public score histories

Summary: Add the observed board history that allows a policy to remember pressure and track previously visible armies.
- **Category:** model inputs · **Size:** M (75–105 min) · **Depends on:** G2.1, G4.1
- **Problem:** Missing one history channel or updating twice at a rollout boundary changes the policy’s effective input.
- **Change:** Implement a versioned `g1v1/history.py` using the feature semantics in `networks/common.py` at Average Joe `5041e63`. Enumerate 24 base planes including seen flags, known structures, last enemy army and age, public totals, time phase and coordinates. Add seven signed change planes each for own and visible enemy armies. Maintain 512-step histories of public opponent land and army. Document padding, visibility, normalization, order and the difference between last seen and currently visible. Preserve player separation. Never use unobserved labels at inference.
- **`done_when`:** `uv run pytest -q tests/test_history.py tests/test_privacy.py` verifies 38×24×24 inputs, two 512-value histories, controlled increments, disappearance, re-observation, window rollover, selective resets and identical encodings on either side of a rollout cut.

### G4.3 — Implement the patch transformer and spatial action head

Summary: Compare a history-aware global policy with the CNN and preserve all pass indices for the reference model.
- **Category:** architecture · **Size:** M (90–115 min) · **Depends on:** G4.2, G1.2
- **Problem:** An agent must connect an impending threat to reinforcements far across the map. Incorrect patch ordering can silently point moves at the wrong cell.
- **Change:** In `g1v1/transformer.py` map 24×24 inputs into 64 non-overlapping 3×3 patch tokens. Prepend a value token and two temporal embeddings. Apply learned positions, pre-normalized self-attention and feed-forward blocks. Unpatch to nine 24×24 action planes. Duplicate the four legal directions for full and half, allow the pass plane as in the reference, and store the exact sampled index. Compute log probabilities in float32. Keep per-index argmax for the reference, log total pass mass separately and support both declared model sizes. Start with a scalar value stub for isolation.
- **`done_when`:** `uv run pytest -q tests/test_transformer.py tests/test_actions.py tests/test_privacy.py` passes 67-token and 5,184-logit checks, corner impulses, correct split decoding, every pass alias, masked sampling, finite gradients and shape-only initialization of the large profile.

### G4.4 — Add the distributional value target

Summary: Compare scalar regression against the published Gaussian-smoothed categorical value head.
- **Category:** learning math · **Size:** M (45–75 min) · **Depends on:** G2.4, G4.3
- **Problem:** A different target construction can masquerade as a trunk improvement.
- **Change:** Add `g1v1/value.py` with 128 equally spaced centers from −1 to +1. Integrate Gaussian mass with σ = 0.04 across bin edges, renormalize, compute cross-entropy and use the predicted expectation for bootstrapping. Keep the target detached. Track out-of-range returns, specify endpoint handling and reject nonfinite input. Compute distribution losses in float32. Keep scalar MSE selectable under a different recipe ID.
- **`done_when`:** `uv run pytest -q tests/test_value.py` matches an independent scalar CDF calculation within 1e-5, returns symmetric mass at zero, normalizes boundary targets and produces finite gradients for extreme logits.

### G4.5 — Reproduce sample selection, entropy and averaged weights

Summary: Implement the optimizer choices independently so each can be disabled during controlled comparisons.
- **Category:** learner · **Size:** M (75–105 min) · **Depends on:** G2.5, G2.6, G4.4
- **Problem:** Keeping only large advantages changes the number and distribution of optimizer examples. Changing the schedule at the same time can obscure why a run wins.
- **Change:** Add `g1v1/schedules.py` and switches in `ppo.py` for normalized absolute-advantage top 25% per device, full-batch control, plain entropy, one epoch, KL target 0.02 and EMA decay 0.999 per iteration. Match the published entropy and learning-rate power laws, naming their step units and bounds with numerical fixtures. Keep γ = 1, λ = 0.9, clip 0.2 and gradient cap 0.267. Log requested versus actual retained rows and updates. Keep the correct G2.4 timeout bootstrap and record the difference from the source’s truncated-row mask. Save EMA and schedule state on resume.
- **`done_when`:** `uv run pytest -q tests/test_selection.py tests/test_schedules.py tests/test_resume.py` passes ties, 25% and 100% selection, incomplete batches, schedule endpoints, EMA hand calculation, and identical continuation after restore.

### G4.6 — Stage the spawn curriculum without contaminating evaluation

Summary: Make progression through five distance bands observable and reversible.
- **Category:** curriculum · **Size:** M (60–90 min) · **Depends on:** G1.4, G4.5
- **Problem:** Close starts reward finishing. An agent can master those boards while failing to expand on distant maps.
- **Change:** Add `g1v1/curriculum.py` with ordered shortest-path bands 2–6, 4–8, 6–13, 11–17 and 17–28. In the reference profile evaluate greedy play against random every 50 iterations over 256 paired maps. Advance at ≥60% outright wins over scheduled games, at most one stage per evaluation. Record which weights drive it. Rebuild the training pool at advances, reset both seat memories, log any interrupted games separately and persist stage and stream cursors. Continue testing Frontier and frozen snapshots on unchanged distant dev maps regardless of stage. Never use promotion or final evidence to advance.
- **`done_when`:** `uv run pytest -q tests/test_curriculum.py` covers threshold edges, incomplete results, one-stage progression, terminal stage, map-pool replacement, restart and independent distant-map evaluation.

## G5 • Decide what to scale and freeze a local reference

### G5.1 — Verify the integrated design at small scale

Summary: Exercise the history transformer, joint rollout, filtering, value head, EMA and checkpoint evaluator together.
- **Category:** integration · **Size:** M (60–90 min) · **Depends on:** G4.6, G3.1
- **Problem:** Shape and unit tests cannot catch a disagreement between the learner and the evaluation adapter.
- **Change:** Add a CPU test profile using reduced dimensions, 4 environments, 16 ticks, two updates, one forced stage change and a minibatch that divides retained rows. Evaluate the same view sequence through the training and frozen-policy paths. Verify current and EMA digests are distinct and selectable. Check raw logits before greedy selection, value expectation, pass mass, reset memories, stage change and resumed decisions. Run full-size shape evaluation only.
- **`done_when`:** `uv run pytest -q tests/test_history_integration.py` passes with no paid device. Stored and reloaded float32 inference agrees to 1e-5. An intentional plane permutation or wrong weight selection fails the fixture.

### G5.2 — Identify the source of gains at equal cost

Summary: Compare the small reference to the first learner, then remove one design choice at a time.
- **Category:** experiment · **Size:** M (60–90 min plus training) · **Depends on:** G5.1, G3.3, G3.2 budget review
- **Problem:** Simultaneously changing model size, memory and training data cannot tell us which change bought strength.
- **Change:** Write `experiments/reference-matrix.md` before launch. Compare the CNN and complete small profile first. For the small profile, independently remove historical inputs, switch to scalar value, retain all rows or fix the final distance band. Evaluate raw and EMA from the same training run. Use identical initialization seeds where shapes permit, shared terrain streams, the same evaluation schedule, equal total ticks and a second analysis at equal elapsed device time. Screen with seed 44 and a predeclared ceiling. Confirm promising contrasts with 45 and 46. Report paired score change against Frontier and older opponents, per-seed spread, timeout rate, latency, throughput and peak memory. Mark unrun contrasts pending.
- **`done_when`:** The matrix and `reports/reference-comparison.md` identify exact configurations, work performed, all completed seeds and rejected hypotheses. Advance only a comparison with positive mean paired improvement and improvement in at least two of three seeds at the chosen cost budget.

### G5.3 — Check readiness for one larger device run

Summary: Bound the cost of moving from the small model toward the published model size.
- **Category:** capacity · **Size:** M (60–90 min plus profiling) · **Depends on:** G5.2, a measured G3.4 pass and explicit capacity
- **Problem:** A full history batch can exhaust device memory before the first optimizer step.
- **Change:** In `g1v1/profile.py` estimate model, optimizer, EMA, board pool, feature buffer, activation and minibatch bytes. Profile a single device with smaller concurrent batches first. Check bfloat16 inference against float32 on fixed fixtures and keep reduction math in float32. Increase concurrency only with at least 20% observed device headroom. Recompute costs after any shape change. Set a deadline, tick ceiling, checkpoint interval, maximum spend and teardown plan. Model a 10M-tick tier before considering 100M. Leave the 100,000-iteration source schedule disabled.
- **`done_when`:** `uv run pytest -q tests/test_capacity.py` rejects missing limits and insufficient headroom. `reports/scale.md` records measured memory, wall time and cost bounds for the exact proposed shape, or an explicit hold if measurements are unavailable.

### G5.4 — Freeze a named reproduction for the challenge program

Summary: Create an immutable opponent with an explicit scale and divergence report, even when original weights are inaccessible.
- **Category:** release · **Size:** M (45–75 min plus evaluation) · **Depends on:** G5.1, G5.2, G5.3 only for scaling beyond the small tier
- **Problem:** A moving local baseline makes improvements impossible to attribute.
- **Change:** Freeze a trained, unmodified reference-design configuration at the actual affordable scale. Use `joe-repro-small` or `joe-repro-large` plus a digest. Record source revision, known deviations, achieved curriculum stage, total ticks, convergence evidence, precision, policy/EMA selection and opponent matrix. Select weights by a rule fixed before evaluation. Store the benchmark artifact through G2.6. Replay its decisions from the release package in isolation. Keep the improved challenger separate even if it scores higher.
- **`done_when`:** `uv run pytest -q tests/test_frozen_opponent.py` rejects missing or altered weights. A second process reproduces the saved action sequence, and `reports/reference-card.md` identifies the exact reproduction and its measured limitations without attributing it to the original authors.
