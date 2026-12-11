# Generals 1v1 • 01 • Build an arena we can trust

[Roadmap and setup](2026-12-11-generals-00-roadmap.md) · [Next batch](2026-12-11-generals-02-ppo.md)

Work in `generals-1v1`. Keep the five historical results read-only. G1.1–G1.7 provide the local evaluation path. G1.8 can wait for permitted replay data while offline work continues. Keep live services and account credentials out of this batch.

## G1 • Rules, visibility and comparable matches

### G1.1 — Resolve two simultaneous choices from one pre-move state

Summary: Wrap the pinned JAX engine with an explicit base-game 1v1 contract and separate termination reasons.
- **Category:** simulator · **Size:** M (60–90 min) · **Depends on:** G0.2, G0.4
- **Problem:** Cartridge2’s alternating moves let the second player react within the same tick. Choosing both moves before resolution changes defense and pursuit.
- **Change:** Implement `g1v1/env.py` around `generals.create_initial_state`, `get_observation` and `step(..., general_trade=True)`. Deliver two private views of the same state. Resolve a joint action once using the simulator’s priority rules. Disable competition modifiers. Emit the last pre-reset observations, winner, tick and separate capture/timeout flags. Give captures precedence at the limit. Never adjudicate by tiles. Adapt the joint-action invariants in Cartridge2 `engine/engine-core/tests/general_environment_contract.rs`.
- **`done_when`:** `uv run pytest -q tests/test_rules.py` passes split rounding, early growth, tick 50, pursuit, opposing moves, mutual general trade, capture at the cap, pure timeout and unchanged second-player input after the first choice.

### G1.2 — Specify one action codec and two explicit pass conventions

Summary: Make the mapping among model indices, replay moves and simulator choices reversible and testable.
- **Category:** interface · **Size:** M (45–75 min) · **Depends on:** G1.1
- **Problem:** Cartridge2 orders directions up/right/down/left. The reference simulator uses up/down/left/right. Average Joe also allocates a pass logit per cell.
- **Change:** Define `g1v1/actions.py` with canonical `[pass,row,col,direction,split]` and channel-major indexing on 24×24. Start with four full and four half channels plus one global pass. Reserve a second version for nine spatial channels in G4.3. Derive the four-way move mask only from the acting view. Mask outside-board sources and destinations. Support pass on every tick and exclusively when no move exists. Retain the exact sampled index for PPO even when multiple indices decode to pass. Reject unknown versions and ambiguous conversions.
- **`done_when`:** `uv run pytest -q tests/test_actions.py` round-trips every cell, direction and split on 17×23 and 23×17. Forced-pass, corners, padding, a one-army source, mountains and four directional sentinels pass. Masked moves have zero sampled probability.

### G1.3 — Enforce a player-only input boundary under fog

Summary: Keep private information out of observations, masks, history, random keys and decision traces.
- **Category:** correctness · **Size:** M (60–90 min) · **Depends on:** G1.2
- **Problem:** Search from a privileged snapshot can leak hidden state even if the board image is redacted.
- **Change:** Create `g1v1/views.py` with a typed player view. Include visible ownership, armies, generals, cities, mountains, unknown ground, undifferentiated fog structures, public totals, clock and allowed map dimensions. Give a policy only its view, own history and a random stream independent of the map key. Never pass engine state, a map seed, pending moves, enemy memory or a diagnostic board. Build two states with different hidden generals and stacks but identical public totals, terrain hints and observed history. Add a positive control that reveals one difference. Keep this fixture reusable for every new policy.
- **`done_when`:** `uv run pytest -q tests/test_privacy.py` proves identical encoded views, masks and Frontier actions under a fixed policy key for both seats, detects the positive control and fails if a hidden coordinate is injected.

### G1.4 — Partition maps and validate the actual spawn geometry

Summary: Separate training, development, promotion and sealed challenge maps by content and seed domain.
- **Category:** evaluation · **Size:** M (60–100 min) · **Depends on:** G0.4, G1.1
- **Problem:** A generator can relax placement constraints. Different seeds can still yield repeated terrain.
- **Change:** Add `g1v1/maps.py`. Keep the 64 legacy maps as regression-only fixtures. Draw height and width independently in 17–23, pad only at the policy boundary to 24, and log exact dimensions, initial city strengths, density and shortest path avoiding mountains. Match the published training prescription separately from the chosen evaluation distribution. Check the realized distance against the requested band. Bound retries and log exclusions. Derive disjoint seed domains. Hash unpadded terrain including cities separately from the seat-independent spawn pair. Deduplicate evaluation terrain under rotations/reflections. Use synthetic final-map fixtures here. Reserve real final-map generation for G7.
- **`done_when`:** `uv run pytest -q tests/test_maps.py` reproduces manifests across chunk sizes, rejects injected cross-split terrain and rotated duplicates, exercises non-square padding and unreachable placements, and never materializes real test secrets.

### G1.5 — Generalize the Frontier runner to accept any frozen policy

Summary: Use the same runner for both scripted players and future learned checkpoints, with two seat assignments per map.
- **Category:** arena · **Size:** M (75–105 min) · **Depends on:** G1.2–G1.4
- **Problem:** Alternating seats while generating a new board every game confounds position and player.
- **Change:** Extract `g1v1/arena.py` from the pilot. Keep its existing wrapper. Register random, Expander, Hunter and frozen Frontier behind `init_memory` and `act(view,memory,key)`. Clone each initial board twice, swapping policy identities. Derive random streams per policy, map and replicate. Reset memory on every game and preserve simulator tie order. Write JSONL with digests, seats, tick count, winner, termination reason, pre-move errors and policy latency. Keep invalid moves and crashes visible. Never silently replace them with waits. Add a short per-player trace option.
- **`done_when`:** `uv run pytest -q tests/test_arena.py` verifies a seat-biased stub scores exactly 50% in paired play, replaying a seed reproduces the action stream, a crash invalidates its pair and the original Frontier wrapper matches a recorded subset.

### G1.6 — Calculate uncertainty over map pairs and detect invalid reports

Summary: Score games from the challenger’s perspective and resample complete pairs to avoid overstating confidence.
- **Category:** statistics · **Size:** M (60–90 min) · **Depends on:** G1.5
- **Problem:** The two games on one map are correlated, and an agent that never finishes can post a misleading score if timeouts disappear.
- **Change:** Implement `g1v1/results.py`. Give wins one point, losses zero and unresolved timeouts half. Average the two games per map. Compute the mean and percentile interval with 10,000 whole-map resamples and a recorded analysis seed. Report win/loss/timeout counts, both seats, duration, latency percentiles, invalids and map strata. Require exactly the scheduled digests and two valid opposite seats per map. Mark missing, constant-score or malformed results ineligible for automatic promotion. Add a comparison mode using the same resampled map indices across candidates on shared boards.
- **`done_when`:** `uv run pytest -q tests/test_results.py` verifies a known mixed sample, 115 wins and 13 timeouts scoring 0.94921875, deterministic intervals under row shuffling, and rejection of incomplete, corrupt or duplicate evidence.

### G1.7 — Reuse Cartridge2’s Bradley–Terry tournament fitter

Summary: Rank a fixed opponent pool with Frontier at zero and always show the direct matchup matrix.
- **Category:** reuse · **Size:** M (45–75 min) · **Depends on:** G0.3, G1.6
- **Problem:** Win rate against random saturates and hides cyclic weaknesses.
- **Change:** Extract `MatchResult`, `fit_ratings` and their required constants from Cartridge2 `trainer/src/trainer/tournament.py` at `b083c615c07f3fc0ab3724c200ddca9e14a43f87` into `g1v1/c2/ratings.py`. Port the pure cases from `trainer/tests/test_tournament.py` and preserve the MIT notice and prior. Convert only complete G1.6 results. Anchor Frontier at zero. Include field digest, counts and pairwise points. Disallow merging incompatible suites and label ratings as local. Avoid the old ONNX registry and evaluation binary.
- **`done_when`:** `uv run pytest -q tests/test_ratings.py` reproduces the upstream fixture ratings within 1e-6, handles all draws and undefeated players, and rejects unknown players, incompatible schedules and inconsistent counts.

### G1.8 — Audit simulator parity on independent 1v1 fixtures

Summary: Establish what the simulator can reproduce before making claims about real Generals.io.
- **Category:** external evidence · **Size:** M (75–110 min plus fixture access) · **Depends on:** G1.1–G1.4
- **Problem:** Upstream reports exact replay parity, but a matching winner can conceal earlier divergence or bad visibility.
- **Change:** Build `g1v1/replay_audit.py` with an offline adapter for authorized base-game records and independent expected boards. Follow the [upstream validation protocol](https://github.com/strakam/generals-bots/tree/954927f508aa47899019d66317cc313af3e9cc19/paper/validation). Cover no-ops, collisions, half-moves, city capture, growth, trade and surrender. Distinguish submitted moves from disrupted moves. Report the first divergent tick and field. Compare both player views where independent views exist. Keep raw records out of Git unless redistribution is permitted. Never generate expected boards with the implementation being checked.
- **`done_when`:** `uv run pytest -q tests/test_replay_audit.py` detects a deliberate one-tick offset and a committed audit summary records provenance, fixture count and mismatches. Mark real-game parity pending without independent data. Require 100 permitted games with zero unexplained board differences and separate visibility evidence before the official challenge.
