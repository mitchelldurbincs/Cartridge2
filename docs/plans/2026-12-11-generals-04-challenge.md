# Generals 1v1 • 04 • Improve the policy and challenge Average Joe

[Roadmap](2026-12-11-generals-00-roadmap.md) · [Arena](2026-12-11-generals-01-arena.md) · [Reference](2026-12-11-generals-03-average-joe.md)

**Objective.** Find a repeatable advantage against a strong fixed opponent while retaining strength across maps and play styles. A single challenge is a test of two frozen policies. Claims about a training method also require independent training seeds.

| Evidence | Permitted conclusion |
|---|---|
| Dev gains against past selves or Frontier | Promising candidate |
| Passing a predeclared match against `joe-repro-<scale>@<digest>` | Beat that particular local reproduction |
| Passing a predeclared match against an authenticated original policy under matched conditions | Beat that identified Average Joe policy under the recorded protocol |
| No original opponent available, missing games, leakage or unverified policy identity | Original comparison pending or invalid |

## G6 • Diagnose losses and test one change at a time

### G6.1 — Reuse the Cartridge2 decision inspector for fogged replays

Summary: Inspect which moves the agent considered using only information it had at that tick.
- **Category:** reuse · **Size:** M (90–115 min) · **Depends on:** G1.5, G3.1
- **Problem:** A final loss does not distinguish a missed threat from a failure to see it. A full-map viewer invites hindsight.
- **Change:** Define `g1v1/trace.py` with immutable game, tick, seat and policy IDs, player-view cells, remembered information, public scores, chosen action, top probabilities, total pass mass, value and termination. Adapt board markup and action probability helpers from `web/frontend/src/GeneralsBoard.svelte`, `DecisionInspector.svelte` and `lib/analysis.ts` in Cartridge2 `b083c615c07f3fc0ab3724c200ddca9e14a43f87`. Keep the MIT notice. Create a minimal read-only `viewer/` with a file loader, tick scrubbing and a seat selector. Distinguish full/half edges and observed/remembered cells. Keep omniscient diagnostics outside player traces. Avoid the existing live game server dependency.
- **`done_when`:** `uv run pytest -q tests/test_trace.py && npm --prefix viewer test` passes a rectangular fog fixture, two choices on one edge, a pass, a stale tick and a seat switch. The player file contains no map seed, hidden location or opponent policy data.

### G6.2 — Turn dev losses into tactical regression cases

Summary: Classify failures before spending compute on architectural changes.
- **Category:** analysis · **Size:** M (60–100 min) · **Depends on:** G6.1, G5.4
- **Problem:** Aggregate wins can rise while a systematic weakness remains exploitable.
- **Change:** Review the first 20 dev losses in fixed seed order against the reproduction and a control sample of 10 wins. If there are fewer losses, state the denominator. Tag opening expansion, city timing, inference under fog, defense, split use, stalling and missed finishes. Find the earliest visible decision that supports each diagnosis. Record tick, visible evidence, chosen move, plausible alternatives, counterexample and uncertainty. Add hand-checkable positions to `tests/fixtures/tactics/`. Use short simulator continuations for hypotheses only. Keep final games out of this collection.
- **`done_when`:** `reports/loss-review.md` ranks failure counts with trace references and states which hypothesis to test first. `uv run pytest -q tests/test_tactics.py` checks legality, viewpoint and known outcomes on at least one immediate win, one necessary defense and one case where waiting is valid.

### G6.3 — Register development comparisons before training variants

Summary: Choose the first experiment from the loss review and lock its controls before viewing any results.
- **Category:** experiment design · **Size:** S (30–50 min) · **Depends on:** G6.2, G3.2
- **Problem:** With several variants and opponent pools, post-hoc selection can make an inconsequential change look promising.
- **Change:** Write `experiments/challengers.md` and a config manifest for each chosen G6.4–G6.6 trial. Specify one variable, the unchanged reference configuration, tick and time ceilings, fresh common development boards, seeds 44/45/46, inference settings and a fixed control pool including Frontier and historical checkpoints. Screen with 44. Confirm with 45/46 if promising. Require ≥2 percentage points mean paired improvement against the reproduction, a gain on at least two seeds and no control opponent dropping by more than 3 points on average. Mark skipped trials explicitly. Register the candidate selection and tie rule in G6.7. Release only selected trials within the authorized compute budget.
- **`done_when`:** Each selected arm has a dated config digest, a falsifiable prediction, one identified difference from control and a keep/drop rule. A dry-run reports total training ticks and costs for screening and confirmation without launching work.

### G6.4 — Test whether pass aliases distort exploration

Summary: Compare the reference’s 576 pass indices with a single pass while holding the rest of training fixed.
- **Category:** ablation · **Size:** M (60–90 min plus runs) · **Depends on:** G4.3, G5.4, G6.3
- **Problem:** Equivalent pass indices can receive disproportionate mass under an entropy bonus. Waiting is also a valid way to accumulate armies.
- **Change:** In `g1v1/actions.py` expose a challenger head with one learned global pass. Preserve the frozen reference. Compare total action entropy and entropy after collapsing pass aliases. Track forced versus voluntary waits, missed captures, expansion by tick 50, point score and timeouts. First verify that replacing the reference pass plane with its log-sum-exp preserves the sampled semantic distribution. Then train one changed head at matched seeds and cost. Record any initial pass bias and avoid treating a forced wait as a tactical error.
- **`done_when`:** `uv run pytest -q tests/test_pass_mass.py` verifies distribution equivalence within 1e-6, a forced pass and finite gradients. A dev comparison in `reports/pass.md` reports both entropy definitions and the G6.3 keep/drop evidence, including a null result if appropriate.

### G6.5 — Test supervision for hidden-general inference

Summary: Teach the shared network to estimate where the enemy general might be without exposing hidden state during play.
- **Category:** ablation · **Size:** M (75–110 min plus runs) · **Depends on:** G1.3, G5.4, G6.3
- **Problem:** Public army growth and partial sightings may provide information that a sparse terminal reward teaches slowly.
- **Change:** Add an auxiliary 24×24 distribution over plausible enemy-general cells to `g1v1/transformer.py`. Derive candidate support from legal player knowledge only. Generate the true pre-move target in a separate training-only label path. Reject label-dependent input features, action masks, history, normalization or sampled decisions. Score hidden ticks separately from already visible ticks. Start with cross-entropy weight 0.1 versus zero at equal compute. Track held-out log loss, top-five recall, contact time and points. Remove the label path and optional head from exported play.
- **`done_when`:** `uv run pytest -q tests/test_auxiliary.py tests/test_privacy.py` proves changing a hidden label changes the auxiliary loss but leaves pre-update logits, values, memory and sampled actions identical. `reports/scouting.md` compares score as well as prediction accuracy under G6.3.

### G6.6 — Test a league of earlier policies against pure self-play

Summary: Measure whether exposure to older opponents reduces forgetting without biasing the PPO batch.
- **Category:** ablation · **Size:** M (80–115 min plus runs) · **Depends on:** G1.7, G2.3, G5.4, G6.3
- **Problem:** A policy can exploit its immediate predecessor while becoming vulnerable to older openings.
- **Change:** Introduce `g1v1/league.py`. For the experimental arm sample opponents once per episode, initially 70% current self, 20% uniformly from the last five frozen checkpoints and 10% from older archived styles. Fall back to self when bins are empty. Keep rival weights fixed within an episode, randomize seats, pin roster digests and save active assignments and memory for resume. Exclude all frozen-player rows from PPO, advantage normalization, top-k selection and value loss. Keep the test opponent and sealed maps outside training. Compare against pure self-play with both elapsed cost and learner-row counts shown.
- **`done_when`:** `uv run pytest -q tests/test_league.py tests/test_resume.py` verifies zero gradient contribution from frozen rows, mixed-seat assignment, cold starts and identical restored opponents. `reports/league.md` includes current and historical matchup matrices and G6.3 evidence.

### G6.7 — Qualify a single challenger on fresh promotion maps

Summary: Apply one predeclared decision rule to the ablations and freeze one candidate before final evaluation.
- **Category:** selection · **Size:** M (60–90 min plus matches) · **Depends on:** G5.4, G6.3 and results for at least one of G6.4–G6.6
- **Problem:** Choosing the luckiest result from many experiments inflates the apparent advantage.
- **Change:** Apply the G6.3 preregistration to each completed arm, including per-seed score changes, timeouts and cost. Exclude single-seed winners from promotion. Test a combination against the best single change before selection. Freeze one digest by dev score, breaking ties by lower p95 latency. Run a single new 200-map paired promotion match against the reproduction. Require lower 95% endpoint >0.50, ≤10% timeouts and zero invalids. A miss returns to development on new data.
- **`done_when`:** `reports/qualification.md` identifies every attempted variant, exclusions, per-seed effects, selection timestamp and 400-game evidence. Only a passing digest proceeds to the sealed match. A hold is documented without consuming any challenge maps.

## G7 • Lock the comparison and report the result

### G7.1 — Authenticate and isolate the opponent adapter

Summary: Verify the exact opponent and the fairness of the policy interface before preparing a challenge.
- **Category:** external dependency · **Size:** M (60–105 min plus access) · **Depends on:** G0.1, G1.3, G1.8 for the official claim, G5.4
- **Problem:** A matching architecture, user name, copied bot or historical profile cannot establish the identity of a deployed policy.
- **Change:** Add `g1v1/opponent.py` and `references/opponent-card.json`. Require an author-attributable weight digest with permitted use, or an authorized fixed-version evaluation service that accepts paired maps and exposes its inference contract. Verify observation order, hidden information, memory reset, move directions, split/pass semantics and reference decisions on supplied fixtures. Run isolated inference with equal device and timing limits. Keep any untrusted executable away from private maps, keys and evaluator internals. If identity or conditions cannot be verified, use only the frozen local reproduction with that label. Do not automate public ladder play.
- **`done_when`:** `uv run pytest -q tests/test_opponent.py` rejects wrong digests, incompatible rules, stale memory and unknown versions. The signed-off card either identifies a verified original with evidence or explicitly confines the match to a named reproduction.

### G7.2 — Preregister the blind match and verify it on synthetic data

Summary: Fix sample size, rules, timing, analysis and failure handling before either player sees a challenge map.
- **Category:** evaluation design · **Size:** M (60–90 min) · **Depends on:** G1.4, G1.6, G6.7 pass, G7.1
- **Problem:** Repeated peeking, dropping difficult boards, asymmetric latency or swapping weights invalidates a head-to-head claim.
- **Change:** Write `experiments/challenge-v1.md` and a canonical, hashed protocol manifest at `experiments/challenge-v1.json`. Bind challenger and opponent digests, preprocessing, history, randomness, simulator commit and analysis version. Use 1,000 new standard 1v1 maps, two games per map with seats swapped, base fog, half-moves, mutual trades, and a 2,048-tick cap. Freeze a documented map distribution calibrated against the independent replay audit. If using a proxy distribution, name it and narrow the claim. Specify matched hardware, no ponder time, a shared numeric decision deadline, warm-up, memory reset, no updates, no replacement of failed boards and no early stopping. Commit only the secret seed digest before play. Implement `g1v1/verdict.py` against synthetic ledgers using G1.6. Freeze the G7.5 scoring, bootstrap settings and decision thresholds in the manifest. Test a win, loss, tie, excessive timeouts, constant samples, missing pair and unauthenticated opponent before freezing the analysis code.
- **`done_when`:** `uv run pytest -q tests/test_challenge_manifest.py tests/test_verdict.py` rejects a changed policy, seed, deadline, analysis setting or missing seat. The preregistration fixes 2,000 games, the G7.5 decision rule and an invalidation policy. No actual final map has been evaluated.

### G7.3 — Rehearse the full series with synthetic opponents

Summary: Prove the challenge runner fails closed on broken schedules, restarts and changed policies.
- **Category:** reliability · **Size:** M (60–100 min) · **Depends on:** G7.2
- **Problem:** Evaluator bugs discovered after opening the final set can invalidate a costly match.
- **Change:** Implement `g1v1/challenge.py` with `challenge` and `audit-series` CLI commands. Verify the manifest and seed commitment. Journal each assignment once through the G0.3 immutable writer. On interruption, restore only unplayed assignments with the same keys. Reject modified, duplicated, missing or disallowed outcomes. Disable score previews. Rehearse the full 2,000-assignment schedule with cheap stubs and a test-only seed domain. Add a small real-engine dry run on dev maps. Make it impossible to mark a rehearsal as official. Record the tested runner and analysis hashes before opening the final split.
- **`done_when`:** `uv run pytest -q tests/test_series.py` reproduces a clean ledger after simulated interruption and rejects altered hashes, a duplicate game, a missing seat, an over-deadline policy and a rehearsal submitted as final.

### G7.4 — Play exactly one sealed series

Summary: Evaluate both frozen policies once and save a complete auditable ledger.
- **Category:** gated experiment · **Size:** S (30–60 min plus matches) · **Depends on:** G7.3, authorized opponent access and a fixed run budget
- **Problem:** A restart, adaptive opponent or silent crash can turn a fixed test into selective sampling.
- **Change:** Use `uv run python -m g1v1 challenge --manifest experiments/challenge-v1.json --ledger runs/challenge-v1` only after checking its inputs and providing the private stream out of band. Generate maps from the committed private stream and check split disjointness. Start fresh memories for each seat assignment. Record map and policy hashes, seat, RNG stream, winner, ticks, timeout, latency, errors and trace digest via G0.3. Suppress interim scores. Resume missing assignments only after documented infrastructure interruption, using original seeds with no outcome replacement. A policy error or timing violation invalidates the claim. Never substitute a reproduction mid-series.
- **`done_when`:** `uv run python -m g1v1 audit-series --manifest experiments/challenge-v1.json --ledger runs/challenge-v1` exits 0 only for exactly 1,000 distinct map pairs, both seats, unchanged identities, complete trace hashes and no protocol violations. Otherwise preserve an invalid-series report and withhold the claim.

### G7.5 — Recompute the verdict from the ledger

Summary: Report which opponent we beat, lost to or failed to distinguish without overstating the result.
- **Category:** analysis · **Size:** M (45–75 min) · **Depends on:** G7.4
- **Problem:** A historical win rate or local rating comparison does not settle the head-to-head question.
- **Change:** Verify the preregistered code hashes. Run the frozen `g1v1/verdict.py` on the read-only ledger and independently cross-check the raw counts and paired score. Score captures 1/0, timeout 0.5, average each seat pair. Use 10,000 whole-map bootstrap draws, fixed analysis seed 20261211, sorted map hashes and 2.5th/97.5th percentiles. Report raw W/L/T, points, interval, seat and map-size splits, latency and protocol identity. Require valid evidence, nondegenerate interval, ≤10% timeouts and lower endpoint >0.50 to claim a win. Upper endpoint <0.50 with the same quality gates means loss. Otherwise mark inconclusive or invalid. State whether the stretch goal of 55% was reached. Label original versus reproduction explicitly. Retire all used maps. A future challenge requires a new preregistration and fresh maps.
- **`done_when`:** The independent calculation agrees with the frozen analysis on counts and paired score. `reports/challenge-v1.md` reproduces the ledger totals and interval, names both exact opponents and states the narrowest supported conclusion.
