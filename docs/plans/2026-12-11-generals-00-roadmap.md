# Generals 1v1 • Roadmap to beating Average Joe

**Goal for standard fog-of-war 1v1.** Beat a named, authenticated Average Joe checkpoint under the same rules and inference budget, on maps neither side used to tune this challenge. Keep a record that another person can reproduce. A win over our own implementation earns a separate label.

**Status on 2026-12-11.** Design only. These five files travel together. Cartridge2 is the source of reusable code and the temporary home of this plan. All new paths, tests and commands below target the root of the future `generals-1v1` repository unless explicitly marked Cartridge2. The commands specify deliverables. No implementation, queue import, training, spending or publication is implied by this document.

## How to use the plan

**45 slices across five files.** Move `docs/plans/2026-12-11-generals-*.md` together. Import all five as drafts into **one Luopan goal in the destination repo**, starting with this file. Follow file number, then document order. The first four slices are at the end of this roadmap. Keep the Frontier starter archive separately for G0.2.

Each slice needs one commit or a recorded measurement when executed. Luopan stores the dependency text but does not enforce it. Release a batch only after its inputs exist. Estimates cover engineering or analysis time only. Long runs are separate from building the tools that run them.

| Batch | Deliverable | Release decision |
|---|---|---|
| 00 · G0 | Identify the target, recover Frontier and bring over tested Cartridge2 primitives | Start with G0.1–G0.4. A missing opponent blocks the official match only. |
| [01 · G1](2026-12-11-generals-01-arena.md) | Private observations, a paired arena, independent rules evidence, reproducible ratings | Require game and leakage tests before learning. Real replay parity is required before claiming transfer to the live game. |
| [02 · G2–G3](2026-12-11-generals-02-ppo.md) | First self-play policy, loss tests, exact restart, CPU smoke and a measured pilot | Stop after G3.1 for the first checkpoint review. G3.2–G3.4 are separate decisions about compute and skill. |
| [03 · G4–G5](2026-12-11-generals-03-average-joe.md) | Average Joe design at two scales, feature-by-feature comparisons, fixed reproduction | Keep a trained reference frozen before trying improvements. |
| [04 · G6–G7](2026-12-11-generals-04-challenge.md) | Diagnose losses, test three ideas, freeze a challenger, conduct one blind match | A missing authentic opponent permits only a reproduction result. A loss is a valid experiment. |

**First useful demo.** At G3.1, make a checkpoint from both players' private trajectories, interrupt and restore it, then play Frontier on both sides of the same fresh map. Inspect a loss from the player's view. Demonstrate a change in action probabilities and a finite update. Playing strength gets its own later test.

## What we know and what we still have to prove

| Prior evidence | Implication |
|---|---|
| Cartridge2 [`b083c61`](https://github.com/mitchelldurbincs/Cartridge2/tree/b083c615c07f3fc0ab3724c200ddca9e14a43f87) implements visible 8×8 play, alternating turns, all-but-one moves and territory adjudication. Its diagnostic found 183 of 200 random games reached the cap by length. | Keep that environment and its existing contracts intact. Neither the AlphaZero snapshot search nor single-agent DQN is the learner for this project. |
| Frontier played 64 generated 19×19 maps in both seats, seeds 1000–1063. Against Expander it went 115 wins, 0 losses, 13 timeouts. Against Hunter it went 126, 0, 2. | Use these as regression fixtures. Retire these maps from strength claims. |
| In Frontier self-play on matched terrain, 7/128 games finished within 1,024 ticks at distant spawns. At 2–6 steps it was 86/128. Extending distant games to 2,048 ticks yielded 79/128. | Test a distance curriculum and track finishes per million ticks. The figures describe scripted policies. The effect on learning is an experiment. |
| [Average Joe](https://github.com/strakam/AverageJoe/tree/5041e635dcf6c87b8b844cb2e244ad3e0abe40d7) reports 81.5% wins in its first 1,000 ranked games. The [published recipe](https://github.com/strakam/AverageJoe/blob/5041e635dcf6c87b8b844cb2e244ad3e0abe40d7/configs/custom/L_7d_gae90.yaml) specifies 512 environments per device × 512 ticks × 100,000 iterations. | About 26.2 billion environment ticks per device at full schedule. The actual checkpoint cost, weights, reuse permission and independent ladder result remain unverified. Matching a historical percentage against other opponents cannot establish a win. |

## How the pieces fit

Run the [pinned MIT simulator](https://github.com/strakam/generals-bots/tree/954927f508aa47899019d66317cc313af3e9cc19), both policies and on-policy PPO updates in JAX. Pass the two private observations from the same tick into independent memories. Submit both actions together. Persist snapshots of the learner and evaluation evidence at update boundaries. Keep database writes, network calls and full game logs out of the per-tick training loop.

| Cartridge2 source at `b083c61` | Use in the new repo |
|---|---|
| `trainer/src/trainer/storage/{artifact_codec,filesystem_backend}.py` | Reuse the actual canonical encoding, digest validation, immutable writes, locks and atomic replacement in G0.3 and G2.6. |
| `trainer/src/trainer/supervise.py` | Reuse POSIX process-group supervision for training and evaluation time limits. Keep a separate GPU cost ceiling. |
| `trainer/src/trainer/tournament.py` and `trainer/tests/test_tournament.py` | Extract the pure Bradley–Terry fit, result types and tests in G1.7. An opponent pool gives trend information alongside direct results. |
| `web/frontend/src/{GeneralsBoard,DecisionInspector}.svelte` and `lib/analysis.ts` | Adapt the board rendering, history and probability overlays for fog, ticks and half-moves in G6.1. |
| `engine/engine-core/tests/general_environment_contract.rs` and `engine/evaluator/src/lib.rs` | Carry over the private joint-action test and deterministic evaluation invariants. Pair every map with its seat swap. Keep Rust off the first training path. |

**Research priorities.** Establish one honest implementation of the published approach. Then test whether a single pass action helps exploration, whether predicting the hidden general helps scouting, and whether training against older opponents prevents forgetting. Hold the training budget fixed per comparison. Choose follow-ups using actual lost positions.

**Evidence standard.** Score captures as 1/0 and unresolved games as ½ per side for evaluation. Publish raw wins, losses, timeouts, errors, seat splits and tail latency. The proposed final test is 1,000 fresh maps × two seats. Require the lower endpoint of a two-sided 95% map-paired bootstrap interval above 50%, at most 10% unresolved games and no protocol violations. Aim for 55% points. G7 fixes the protocol before any final games. These thresholds are proposed project decisions, independent of the authors' claims.

## G0 • Foundation and provenance

### G0.1 — Establish which opponent we can actually challenge

Summary: Distinguish an authenticated Average Joe policy from a local reproduction and record the evidence needed to run each.
- **Category:** research · **Size:** S (30–45 min) · **Depends on:** none
- **Problem:** A configuration, a public profile and a trained policy are different artifacts.
- **Change:** In the destination repo write `docs/reference.md` and `references/average-joe.json`. Pin `strakam/AverageJoe@5041e635dcf6c87b8b844cb2e244ad3e0abe40d7`. Record the source of each claim, license status, authorized evaluation method, exact weights digest or authenticated service version, inference settings, rules and any missing inputs. Use `unavailable`, `reproduction` and `verified-original` as distinct statuses. Do not ingest third-party source or weights without established rights. An unavailable target still allows an independent implementation from the design.
- **`done_when`:** A reviewer can follow the reference links and identify the exact opponent or the specific missing evidence. The record explicitly says whether an official comparison is possible.

### G0.2 — Recover the original Frontier pilot without changing its behavior

Summary: Put the existing bot, checks and all five result files under version control in the future Generals project.
- **Category:** migration · **Size:** M (45–75 min) · **Depends on:** G0.1
- **Problem:** The prototype and JSON results were outside Cartridge2. Moving the plans alone does not transfer them.
- **Change:** Use the existing local `generals-1v1` scaffold if present. Otherwise recover the earlier `generals-1v1.zip` (SHA-256 `dea73fb5c5f0ea924ae6fbf81e2609c2ef6b1a726dcf6a84f0a092b82ea8443e`). If neither is available, mark this slice blocked and preserve historical numbers as unverified. Keep `arena.py`, `check.py`, `verify_results.py`, and `benchmarks/{expander,hunter,self,self-close,self-long}.json`. Point verification at that directory. Consolidate dependencies in `pyproject.toml` and `uv.lock` on Python 3.12, JAX/JAXlib 0.12.1, NumPy 2.5.5 and `strakam/generals-bots@954927f508aa47899019d66317cc313af3e9cc19`. Include pytest and Optax. Keep the original CLI. Exclude virtualenvs, secrets and runtime outputs.
- **`done_when`:** `uv sync --locked && uv run check.py && uv run verify_results.py` exits 0 on CPU and verifies five 64-map pairs of seats, identical terrain across spawn settings and matching short/long results through tick 1,024.

### G0.3 — Bring over Cartridge2’s actual evidence and supervision code

Summary: Preserve proven storage and timeout behavior without installing the old trainer stack.
- **Category:** reuse · **Size:** M (60–90 min) · **Depends on:** G0.2
- **Problem:** Checkpoints and measurements must survive crashes, while importing the whole trainer would bring in unrelated runtimes.
- **Change:** From `mitchelldurbincs/Cartridge2@b083c615c07f3fc0ab3724c200ddca9e14a43f87` take `trainer/src/trainer/storage/artifact_codec.py`, `storage/filesystem_backend.py` relative to that trainer package and `trainer/src/trainer/supervise.py` into `g1v1/c2/`. Keep sibling imports working. Preserve the MIT notice, record upstream paths, file hashes and edits in `THIRD_PARTY.md`. Test canonical JSON, nonfinite rejection, conflicting immutable writes, interrupted pointer replacement and POSIX child cleanup. Use local filesystems with hard links and fsync.
- **`done_when`:** `uv run pytest -q tests/test_c2_io.py tests/test_supervise.py` passes without Torch, ONNX, PostgreSQL or Crucible. A timed-out child returns 124 and no descendant survives.

### G0.4 — Give each run a reproducible identity

Summary: Record the rules, data, code, model and compute limits before producing results.
- **Category:** infrastructure · **Size:** M (60–90 min) · **Depends on:** G0.3
- **Problem:** A checkpoint name cannot distinguish rule changes, map leakage or altered inference.
- **Change:** Implement `g1v1/manifest.py` using the migrated codec. Define schema v1 with code revision and dirty-diff digest, lockfile and simulator digests, rules ID, action and observation schemas, model/config hash, precision, device, seed streams, split digest, parent checkpoint, max ticks and wall time. Hash the immutable recipe separately from timestamps. Reserve `runs/<run-id>/` for runtime data. Write one tiny example to `tests/fixtures/`. Disallow incompatible resumes and network publication by default.
- **`done_when`:** `uv run pytest -q tests/test_manifest.py` passes deterministic hashing, required-field, changed-rule, changed-seed and incompatible-parent cases. Identical inputs in different directories yield the same recipe ID.
