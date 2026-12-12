# Engineering changes

## 2026-12-12 — course final report structure

- Reorganize the six-page report into an abstract, introduction, problem setting, experimental results, and conclusion. Add the paired Harmonies results table and account for all unfinished matches.

## 2026-12-11 — course final report

- Revise the six-page paper around the original course poster, game-level outcome matrix, Cascadia evaluator test, and a recorded Century consultation. Add six external research references and link the underlying project audits.

- Add the English course final report covering the benchmark, the frozen 9-by-16 evaluation, development traces, and the online consultation audit.
- Provide a standard single-column LaTeX article source for the final report. Expand the report to six pages with title-level results, additional case evidence, and evaluation details.

## 2026-12-02 — inference-time consultation evidence

- Reconcile consultation coverage, token truncation, and action adoption in the course evaluation. Compare the formal panel to the separate paired Harmonies pilot.

## 2026-12-01 — course evaluation baseline documentation

- Document V3 opponent construction, seat-swapped calibration, the 16-game roster, and the roles of K=0, direct play, and historical references.

## 2026-11-30 — course Agent development budget and major failures

- Reconcile first and adopted development attempts across 144 combinations, summarize actual practice and gateway time, and document failures with verified execution or game consequences.

## 2026-12-01 — course Agent capability scoring across all games

- Code every model and game on five development capabilities, retain 720 evidence-backed judgments with missingness, and report per-model score coverage and descriptive associations with K=0 outcomes.

## 2026-12-01 — full course development capability analysis

- Analyze the 144 development sessions across five capability dimensions and add a per-case dialogue evidence index with links to outcome data.

## 2026-12-01 — course Agent development capability rubric

- Define five observable development capabilities and use the original Dominion and Harmonies conversations to code all nine models in each game.

## 2026-12-01 — course Agent solution comparison

- Compare the nine models by their frozen strategies, task-level outcomes and delivery failures. Include all 144 K=0 results and link the underlying case evidence.

## 2026-12-01 — configurable course development request deadline

- Allow a per-route development request deadline and record it in the run plan. Keep the blind-test consultation deadline at 120 seconds. Drain in-flight requests within the applicable deadline when the controller exits.

## 2026-12-01 — targeted course makeup runs

- Accept an exact list of game and model pairs so a makeup run can evaluate interrupted cases independently of the existing case results.
- Allow opted-in count preflights to back off after transient upstream HTTP failures. Both model adapters can back off after an explicit HTTP 429 generation rejection under the original request deadline and reservation.

## 2026-11-30 — course Agent research findings

- Analyze the completed 144-case course cohort across six dimensions and document supporting statistics, counterexamples and evidence limits.

## 2026-11-30 — full course Agent failure review

- Document the 144 game-model combinations with final and pending outcomes, executable failure witnesses, consultation diagnostics and frozen-code references.

## 2026-11-30 — two-game course Agent development review

- Package the Harmonies and Dominion development prompt, nine-model timelines, frozen-tool results, failure cases and review questions in one handoff document.

## 2026-11-30 — sixteen-game course evaluation

- Extend the original-game course runner to all 16 V3 games and nine native Agent models. Retain the four-game defaults for reproducing the first batch.
- Carry forward validated complete cases and recover cache-only submission failures from trusted snapshots. Preserve the first batch's result files and source submissions.
- Support opt-in backoff for explicit Anthropic HTTP 429 rejections under the existing request deadline and ledger reservation.

## 2026-11-30 — isolated course Agent runner

- Add the four-game course runner, public task packs, V3 referee mode, immutable submissions, and isolated native Codex and Claude Code development.
- Meter Anthropic Messages and OpenAI Responses with durable consultation IDs, and report per-game completion, win points and usage from independent seat-balanced matches.

## 2026-11-30 — course-track base-game implementation handoff

- Add a standalone implementation protocol for a course Agent evaluation track over the unchanged base games: common descriptions and observations, uniform adaptation, frozen V3 opponents, and same-submission 0/1/2/4 call caps. Exclude future environment variants and link the handoff from the V2 overview. This documentation does not claim the evaluator or an Agent study has run.

## 2026-11-29 — BoardGameBench 2.1.0

- Update the package and runtime versions to `2.1.0`. Publish the evaluator's V3 roster for all 16 duel games and document the direct matchups. Add the chosen Dominion low tier and the El Dorado middle and low tiers to the evaluator's policy factory.

## 2026-11-29 — targeted white-box opponents for ten duel settings

- Add the game-specific planners and growth or action-family profiles. Add a V2 opponent roster for the verified strong tiers and the previously calibrated middle and weak tiers. The roster also selects the Machi Koro race planner.

## 2026-12-01 — Machi Koro landmark race policy

- Add the evaluator-side `machi_race_v1` profile, a revised Machi Koro difficulty roster, and a regression for keeping a winning dice result. The 16-game original roster remains available for reproducing earlier evaluations.

## 2026-12-01 — frozen V2 white-box difficulty tiers

- Add an evaluator-only roster and policy loader for 16 three-tier duel baselines. Add a swap-seat tournament runner with failure-aware reporting, and a verified Harmonies adapter and weak-tier rebuild from the frozen P0 artifacts.

## 2026-11-30 — clarify the V2 agent task contract

- Define the white-box baselines as evaluator-only black-box opponents and require agents to develop their own strategy tools from public rules and bounded real games. Update the entry-point documentation and mark the shared-tool comparison design as historical; no historical result is reclassified as a new-task evaluation.

## 2026-12-01 — BoardGameBench 2.0.0

- Set the package and runtime versions to `2.0.0`. Pin the 16 white-box references, their policy entry points, and the local Harmonies P0 artifact in the V2 release inventory. Document the paired evaluation setup and retain the frozen V1.7.4 policy pool as a historical reference.

## 2026-11-29 — sustained duel planner iteration

- Add the verified Stone Age round planning/settlement policy and the improved Toy Battle white-box rollout candidate. Add full legal-game and live-state checks and record the adaptive per-game panels.

## 2026-11-29 — deeper per-game white-box planner release

- Add opt-in public strategies for both Century games and Clever, a trusted round planner for Targi, legality and live-state tests, and the cross-game report. Preserve the previous official pool.

## 2026-11-29 — game-specific public-planner candidates

- Add rule-based profiles for the other 15 formal duel tasks, bounded public-belief planning, paired evaluation tooling and fixed-source result documentation. Harmonies keeps the existing P0.

## 2026-11-29 — Harmonies P0 second optimization pass

- Report paired search and valuation variants, scenario batch counts, and actual CPU and tail latency. Retain local frozen artifacts for the paired racing candidate.

## 2026-11-30 — publish 24-game mirror dose pilot audit

- Publish the complete 0/1/2/4 consultation pilot report with all 24 terminal scores, seed-paired outcome deltas, actual gateway usage and latency, mirror CPU accounting, and action-change checks. Keep per-game ledgers, hidden seeds, private routing and audit scripts in ignored local outputs.

## 2026-11-29 — Harmonies P0 search exploration

- Record paired evaluation of lightweight P0 planner variants, their decision latency, and the unchanged P0 strength reference. Local sources, frozen binaries and full game ledgers remain in ignored experiment outputs.

## 2026-11-30 — isolated fixed-program mirror opponent

- Add an opt-in `mirror_p0` opponent for fresh, hash-pinned P-profile cohorts. The trusted referee sends only the opponent seat's public observation and indexed legal actions to a separate sandbox running the frozen zero-goal `play.Policy` and `planner_base`; mirror CPU and wall usage are recorded separately, and invalid actions fail closed.
- Verify a two-seat K0 acceptance pair with identical physical-player action histories, natural 105:103 / 103:105 outcomes, zero online calls and no random takeover. Keep mirror raw traces, hidden seeds and private routing outside Git.

## 2026-11-30 — dose opponent-validity record

- Publish the separate K0-only `search_180` and `search_900` calibration outcomes, including the discarded referee-timeout probe, the zero-call P0 baseline identity and the unresolved win-point ceiling. Keep individual runs, hidden seeds, private routing and launch scripts in ignored outputs.

## 2026-11-30 — long opponent response handling for dose cohorts

- Raise the shared P0/P1/P2/P4 per-decision wait to 1,100 seconds, below the unchanged 1,200-second whole-match wall cap. A `search_900` referee response exceeded the original 180-second wait and produced an invalid `agent_failure` during zero-call calibration; preserve that run as a failed infrastructure probe and rerun fresh calibration roots.

## 2026-11-30 — parallel sparse-consultation dose runner

- Add program-only P0/P1/P2/P4 profiles with matched local budgets and hard per-game model-call caps of 0/1/2/4. Keep the model SDK importable for P0 and treat an unfinished program match as a failure without random takeover.
- Add an evaluator-only, hash-pinned fixed-submission entry for fresh cohorts, a private shared seed-key input for paired games across isolated referee processes, and a configurable per-root test concurrency. Preserve the previous L2 and trusted frozen-evaluation paths.
- Verify 118 targeted pilot-run tests, including zero/four-call gateway limits, fixed-source import and cross-root seed pairing. Keep the adapted participant program, private key, route, launch scripts and raw games in ignored outputs.

## 2026-11-29 — four-arm consultation-dose protocol

- Document a nested fixed schedule for 0/1/2/4 consultations in one paired Harmonies cohort, including the current L2-only runner gaps, zero-call hard cap, frozen adapter requirement and per-arm resource accounting. No new dose-run implementation or games are claimed.

## 2026-11-29 — bounded strategic-goal pilot artifact and audit

- Run one opt-in GPT-6.2 Harmonies L2 condition with a fixed local C++ planner that accepts bounded public card/layout goals, retaining the exact prior binary for zero-goal fallback. Publish a mechanism report and public-state counterfactual audit; keep binaries, source, trajectories, launch script and private routing in ignored local outputs.

## 2026-11-29 — persistent open strategic-plan contract

- Clarify the V2 open-interface documentation after the one-game action-impact audit: Agent-authored strategic memory must feed later low-level decisions through a generic bounded objective hook, with public-state sensitivity checked before paid runs. Update stale online-runtime status without claiming frozen RL/search fusion.

## 2026-11-29 — reproducible one-game L2 condition pilots

- Add opt-in frozen-opponent selection, exact development guidance, validated starter submission and per-development input/output token ceilings to the Harmonies pilot runner. Pin the starter hash and publish it before development so a short iteration still has one valid evaluation game; record whether the developer actually revised it.
- Enforce the installed-dependency allowlist for automatic starter checkpoints, and preserve resume compatibility with pilot configs predating the two optional fields. Verify 78 targeted pilot-run/GT checks plus CLI and staged-diff checks; private model routing and raw per-game traces stay in ignored outputs.
- Clarify the published one-game result with terminal card-level score and opportunity-cost checks so an action change is not mistaken for a demonstrated strategic benefit.

## 2026-11-29 — opt-in two-consultation Harmonies smoke

- Add an opt-in program-only L2 profile that caps each match at two metered model requests, exposes a generic local consultation helper, rejects Codex handoff/early exit, and leaves existing deployment profiles unchanged.
- Allow a bounded development duration and a no-direct-control schedule for the first GPT-6.2-Astra smoke; no private route or credentials enter Git.
- Verify 100 targeted pilot-run/gateway checks and real wrapper/socket acceptance; retain the denied zero-generation route attempt and the successful one-generation model acceptance as separate ignored local ledgers.

## 2026-11-29 — GPT-6.2 three-game feasibility protocol

- Document a bounded, three-game GPT-6.2 pilot with a zero-cost broker gate, at most two paid preflight requests (development and in-game consultation), two paired evaluation seeds per game and full online-on/off cost accounting. This is a protocol only; the trusted online broker and GPT-6.2 route remain unverified.

## 2026-11-29 — open strategic-interface feasibility probes

- Add a read-only Harmonies trace probe that checks action legality, frozen-policy replay and same-public-state proposal divergence from archived or new development trajectories.
- Record a staged open-interface comparison and acceptance protocol, with actual no-model trace/search-cost pilot outcomes and explicit limits. Keep raw trajectories, match results and budgets in ignored outputs.

## 2026-11-29 — open strategic-interface task design

- Document an open agent-authored adapter and sparse online consultation contract over frozen RL/search tools, including a no-online-model ablation and deterministic fallback.
- Reclassify the earlier fixed animal/terrain mode proposal as a mechanism control. This remains design work; the online consultation and frozen-policy tool broker are not yet implemented.

## 2026-11-29 — capacity study result and reproducible confirmation

- Record 20 completed screening runs, two parameter-matched width controls, 28 complete development panels, and 20 independent training repeats with 30 complete held-out panels.
- Publish paired, training-seed-aware confirmation analysis and preserve frozen configs, checkpoints and evaluations in the ignored local output tree. Keep the high-compute search challenge conditional on the preregistered gate.
- Complete the four-game h512 conditional screen and same-seed development comparisons; record its single-training-seed limit.

## 2026-11-29 — in-game strategist fusion contract

- Specify black-box policy routing and the proposed bounded RL-candidate/search-objective interface for strategic commands; distinguish existing `win/score` support from the animal/terrain component hook still to be built.
- Keep the model outside the trusted search/referee boundary and preserve per-game policy state and cumulative search cost. Documentation only; no new controller or model trial.

## 2026-11-29 — budgeted in-game strategist protocol

- Document the proposed in-game consultation boundary, structured high-level control, local call gate, deterministic fallback and cost accounting for a fixed Harmonies executor.
- Repoint the V2 overview to this current research setting and retain the earlier offline program-development design as an alternative. This is documentation only; no controller or new game trial is implemented.

## 2026-11-29 — guided architecture variants and same-GPU capacity gate

- Add versioned guided-policy options for field attention, four-layer residual node encoding, split actor/critic trunks, and public-board neighbor encoding for Patchwork and Harmonies. Old checkpoints keep the pooled default and still load strictly.
- Verify action reordering, cross-record field ownership, spatial target alignment, gradient flow, save/load and real CUDA updates. Keep the previous width-run source snapshot untouched.
- Record a 1/2/4 jobs-per-A100 throughput pilot and a conservative mixed-concurrency allocation for the first 20 training cells.

## 2026-11-29 — Agent capability validation design

- Record a falsifiable V2 capability ladder and task-validity gates for rule changes, opponent lineages, blind paired evaluation and resource accounting.
- Link the design from the V2 overview and retain an iterative task record; this update adds no rule variants, Agent trials or benchmark result.

## 2026-11-29 — capacity and architecture experiment design

- Document the complete, gated experiment space for model width, representation, policy/value heads, learning signals and data scale, with a measured 1/2/4 jobs-per-GPU packing gate, per-host CPU budgets and resource ceilings.
- Freeze six local width-pilot configurations and source in ignored outputs; preserve all previous models and user work. All six pilot checkpoints load and return a legal action. No new architecture code or held-out strength result is published in this update.

## 2026-11-28 — Sol direct-play token audit

- Record the installed Codex CLI version in new pilot provenance rather than a historical constant.
- Add an explicit direct-only calibration schedule and L80 diagnostic profile; keep the attempted direct game separate from developed submissions.
- Audit the completed Sol game's per-request usage and serialized input; remove an untested higher-budget profile after the user paused further runs.

## 2026-11-16 — frozen search challenge for pilot submissions

- Check the execution host's full native runtime and one supervised sandbox command before creating the challenge or dispatching any GT games; record host and preflight accounting.
- Allow the trusted pilot boundary to load frozen Harmonies terminal search alongside the existing RL opponent; record search identity, separate CPU/time, score components, and budget violations.
- Support single-seat evaluation shards and an eight-process challenge runner, assigning two agent cores and one search core per match without changing agent deployment budgets or redeveloping submissions.
- Preserve all completed resource-study artifacts and export a sanitized full interaction archive outside Git.

## 2026-11-16 — live parallel development dispatch

- Guard worker execution with a process lock and full specification fingerprint; overlapping dispatch waits for the same completed trial instead of repeating it, while failed or interrupted workers remain non-retriable.
- Support three developer slots with the existing host-half CPU check and shared API pacing; permit advance dispatch of an unstarted trial without restarting active development or editing environment source.
- Add an external shared admission guard for live gateways: transport failures hold all new requests, one cooldown controller checks DNS without model probes, and in-flight settlement/local work continue under unchanged deadlines.

## 2026-11-16 — sparse exploration continuation and slow network recovery

- Parameterize independent development repeats and calibration seed pairs; continue unstarted trials under the stopped parent study's original deadline and reuse immutable evaluation prefixes without replay.
- Add opt-in 30/60 second token-preflight backoff under the existing request deadline, plus low-frequency DNS gating and a cooldown before later tasks after terminal preflight failures.
- Keep failed trials and their usage, avoid generation retries, and distinguish reused evidence from newly executed evaluations in reports.

## 2026-11-16 — paired Astra study with paced requests

- Parameterize the study model and developer slots; reuse hash-verified private seed keys and unchanged resource bundles without replaying historical evaluations.
- Share a trusted cross-process request-start interval within a study, charging waits to existing deadlines; stop new dispatch after infrastructure failures without retrying model generations or whole trials.
- Preserve managed submissions after native-controller errors while correctly classifying the development as an infrastructure failure; keep intentional quota-exhaustion handoff unchanged.

## 2026-11-16 — preregistered development resource study

- Parameterize development budgets, paired evaluation size and control inclusion while preserving pilot defaults; enforce GT game limits in immutable trusted run fields.
- Add explicit archived-snapshot evaluation with source/hash checks, paired private seed schedules, and resource samples at publication.
- Add a bounded study queue for three unique historical strategies and twelve fresh developments, with disjoint CPU slots, fixed L20 evaluation and no hidden-score selection.

## 2026-11-16 — bounded token-preflight transport recovery

- Retry only token-count transport failures up to three attempts with 0.5/1 second backoff, under the same request deadline and preflight lease; preserve each failed-attempt diagnostic.
- Report exhausted DNS failures explicitly. HTTP rejections, invalid responses, model generations and experiment failures are not automatically retried.
- Preserve failed c5 accounting and prepare fresh c6 development under the existing overall deadline.

## 2026-11-16 — managed pilot jobs and atomic submission

- Add a trusted namespace job broker: packaging and experiment jobs survive native-controller exit in the same metered sandbox; close job/model admission, drain existing jobs, and enforce aggregate CPU/RSS/wall limits.
- Publish immutable strategy snapshots and evaluation entry metadata atomically; failed publication preserves the previous version, and freeze serializes with publish.
- Support explicitly pinned GPT-5.6-sol medium and add a one-generation native quota-exit acceptance mode; retain existing Astra trials and private routing outside Git.

## 2026-11-16 — observable pilot development walkthrough

- Document the participant's stepwise c3 development using native event IDs, code snapshots, completed and unfinished simulator comparisons, validation outputs and ten GT games.
- Distinguish the early frozen submission from later unsubmitted changes, and participant strategy work from external infrastructure calibration; no experiments or strategies changed.

## 2026-11-15 — pilot result and resource delivery

- Publish the c3/c4 result report with source/runtime/submission provenance, valid paired comparisons, retained infrastructure failures and bounded resource-accounting claims.
- Verify all 20 c4 matches completed naturally, all model requests settled, per-match quotas held and controllers cleaned up; retain full ignored runtime artifacts and private service material outside Git.

## 2026-11-15 — pilot c4 timeout settlement and frozen evaluation

- Drain an existing upstream generation after a local controller disconnect, within the original request deadline; wait for preflight and usage settlement before resuming, charging the wait to the same wall ledger.
- Add explicit fresh-cohort evaluation of a hash-verified frozen submission, configurable deployment profiles, and preserved original deadline; never reset old match states or budgets.
- Add cross-run resource auditing, including failed trials, standalone transport probes, unsettled reservations, resource overshoot and cleanup evidence.

## 2026-11-15 — pilot c3 serialized-input calibration

- Preserve c2 no-valid-submission evidence and resource usage after conservative preflight rejected a context expansion.
- Raise the uniform per-request preflight ceiling to 128K while retaining 32K native compaction, cumulative per-task budgets and the original deadline; start from a fresh blank workspace, with no strategy inherited from calibration trials.

## 2026-11-15 — pilot c2 context calibration and development handoff

- Retain the stopped c1 configuration trial and all usage; raise the native compaction threshold from 20K to 32K before a fresh full cohort, with unchanged per-task cumulative quotas and overall deadline.
- Add the system Python alias and allow registered development programs to continue under the same GT/resource ledgers after model exhaustion, without a free checkpoint or additional model call.

## 2026-11-15 — V2 isolated native Codex pilot c1

- Add persistent GT/model ledgers, public SDK, namespace sandbox and monitored process-tree resource termination; keep private routes and experiment data outside Git.
- Add one-development/frozen-submission paired calibration queue, independent test workspaces, bounded continuation, safe snapshots and optional C/C++ runtime.
- Validate real native multi-action execution and checkpoint completion; expose estimated-input counting and sampled CPU/RSS limitations. Calibrate a uniform 64K per-request input ceiling before experiments; retain cumulative budgets.

## 2026-11-15 — close V1 and open V2 preparation

- Add the V1 delivery index, explicit rule/evaluation limits, frozen-source retrieval instructions and V2 handoff; publish the annotated `v1-final` tag.
- Preserve uncommitted platform/version drafts and local artifacts; distinguish tracked package 0.6.7 from the research-stage label. No rules, models or experiment queues changed.

## 2026-11-14 — historical direct-play resource accounting

- Reconcile all 432 scheduled V175 matches and 17,091 response records, separating inclusive cache/reasoning fields, missing usage, incomplete matches, parent CPU time, search time and API waiting.
- Add a read-only audit script and accounting regressions; cross-check the existing final summary and saved DeepSeek totals. Document per-tool settings and per-game consumption for future benchmark budgets.
- Keep private prices and historical monetary estimates in ignored local output, with no connection details in the public report. No new inference, training or queue resumption.

## 2026-11-14 — fixed game settings and proposed variant evaluation

- Document the exact configuration/rules identities, setup, actions, scoring, information boundaries and coverage limits of all 17 two-player implementations; distinguish the 16-game opponent pool from research-only Five Tribes.
- Separate official alternative content, custom benchmark variants, new instances and new opponents. Propose eight single-factor variants across four games and a resource-accounted agent-development comparison, explicitly unimplemented.
- Cross-check configuration identities and local source links, retain unresolved rule boundaries, and link the reference from the README. No environment, policy, experiment queue or paused platform work changes.

## 2026-11-02 — pause direct-play inference at user request

- Stop the active queue and its CLI descendants; preserve completed records and original interrupted results, classify eight user-stopped games and cancel six pending games.
- Publish the pause snapshot and recorded DeepSeek token categories; keep gateway prices, credentials and wiring private, and distinguish usage estimates from billing receipts.

## 2026-11-01 — V1.7.5 direct text play runner

- Add public-observation direct decisions against frozen learned and 900-second search opponents, with lossless legal-action tables and printed component catalogues for all 16 games.
- Add a bounded per-provider parallel queue, isolated process groups, paired seats, explicit incomplete statuses, rate-limit checkpoint recovery, raw call/trajectory evidence and live summaries. Private CLI/API wiring stays outside Git.
- Preserve the paused controlled-GT platform work. Verify public input boundaries, full simulator matches, schedule alignment, rate-limit recovery and subprocess timeout cleanup.

## 2026-11-01 — close the authorized Toy Battle 32-game batch

- Publish the completed one-wave 900-second search comparison, costs and role update. Preserve the earlier stopped-run report and attach explicit incremental evidence to the updated local opponent catalogue.
- Verify all 32 result hashes and frozen policy identities; every game terminates within budget. No game rules, models or search settings changed; no other queue resumed.

## 2026-11-01 — V1.7.4 / 0.6.7 frozen mixed opponent pool

- Export 101 immutable policy configurations across 16 fixed two-player games, including nested model dependencies, source archives, hashes and relocated loading.
- Add common mixed-policy matches, explicit per-game search budgets, paired-seat reporting, descriptive style profiles and an opponent-role catalogue. Incomplete outcomes remain unknown; over-budget search members are excluded from qualified roles.
- Preserve completed calibration evidence and stop all three queues after the user corrected the oversized schedule. Cancel unstarted supplemental panels; do not retry or resume the remaining matches.
- Verify 132 targeted checks, 152 saved public trajectory replays, all 101 real opponent loading/action fingerprints, and the isolated 0.6.7 wheel payload. Report these engineering checks separately from new benchmark matches.

## 2026-11-01 — V1.7.3 bounded exploration delivery

- Document eight-task frozen confirmation, long-budget search checks, retained model lineage, trajectories, resource accounting limits and recovery commands.
- Keep original baselines and failed runs; expose experimental retained candidates through a separate local manifest rather than overwriting the released policy pool.
- Verify 65 related tests and real CUDA behavior/update contracts; clarify Harmonies' action-only prior adapter and optional actor-only expert replay.

## 2026-11-01 — separate expert replay value supervision

- Allow PPO expert replay to retain action imitation while disabling expert-policy terminal value and score-component targets; on-policy value learning and initial BC defaults remain intact.
- Verify that actor-only replay has no direct gradient on critic/auxiliary heads and is invariant to expert return labels.

## 2026-11-01 — finite low-temperature prior KL

- Compute the frozen-prior KL from finite log-probabilities on the shared legal support. Valid FP32 probabilities that underflow to zero no longer produce spurious infinite losses.
- Check padded-action exclusion, support mismatches, gradients and agreement with a double-precision reference; preserve the real nonfinite-loss guard.

## 2026-11-01 — aligned stochastic-policy temperatures

- Add positive sampling temperatures to guided actor rollouts; record each behavior temperature and apply it to PPO probabilities, entropy and prior KL.
- Keep greedy evaluation and supervised expert targets unchanged, and preserve default-temperature checkpoints.
- Verify sampled-action likelihoods against recomputed PPO likelihoods and unchanged greedy behavior.

## 2026-11-01 — distinct imitation and PPO update rates

- Allow separately validated learning rates for expert initialization and PPO, retaining the original single-rate default.
- Switch optimizer groups at the phase boundary while keeping optimizer state and resume configuration checks.

## 2026-11-01 — immutable residual-strength policy variants

- Add a checkpoint utility that scales only learned actor corrections while retaining the frozen prior, encoder, critic and auxiliary heads.
- Preserve source checkpoints and record source hashes/scales; verify exact residual scaling and unchanged value outputs.

## 2026-11-01 — bounded teacher/student mixture data collection

- Extend expert labeling with an explicit seeded teacher execution probability, preserving default pure-student trajectories and recording which policy actually acted.
- Keep terminal returns tied to the executed mixture and reject mixed execution with action-history guards or evaluation-match mode.
- Check that a 100% teacher mixture reproduces the teacher trajectory and real outcome.

## 2026-11-01 — configurable paired development and confirmation panels

- Parameterize asynchronous evaluation seeds/counts/output splits, reject overlapping development/confirmation seeds and incompatible cached panels, and retry incomplete candidates.
- Keep quick-panel and wider-panel selection independent; selected weights remain frozen before fresh confirmation.
- Add regression coverage for selection isolation and missing-result recovery.

## 2026-11-01 — controlled prior softening and repeated expert initialization

- Allow explicit positive policy-prior scaling with identical scaling in expert replay and acting; preserve the greedy initial action and immutable datasets.
- Support a new warm-start run that repeats imitation on expanded data, with strict frozen vocabulary and target-schema checks.
- Verify scaling, no input mutation, and invalid-scale rejection; eleven guided tests pass.

## 2026-11-01 — asynchronous search checks and student-state expert labels

- Add fixed-search versus immutable-student matches without pausing learners.
- Add label mode that executes the student action while storing a separate
  teacher action and candidate estimates. Actual terminal returns remain those
  of the executed trajectory; counterfactual teacher rewards are not fabricated.
- Verify that teacher labeling leaves the student's complete trajectory and
  outcome unchanged, and keeps suggested actions aligned with legal candidates.

## 2026-11-01 — freeze vocabulary identity across source snapshots

- Exclude Python import metadata from default public vocabularies, preventing
  source-directory strings from changing token IDs between identical releases.
- Save explicit symbol tables with guided checkpoints and support validated
  legacy sidecars. Training uses the dataset's frozen vocabulary; no checkpoint
  mismatch check is bypassed and existing running jobs remain unchanged.
- Verify moved-source invariance and legacy roundtrips; compare all eight
  existing models' logits, values and component heads before/after compatibility.

## 2026-11-01 — selective expert supervision and prior retention

- Add hard and selective expert targets: retain the frozen prior distribution
  when the teacher keeps its action or has insufficient candidate samples.
- Add optional PPO KL regularization toward the frozen policy, keeping the
  original soft-target runs unchanged through their immutable source releases.
- Check target alignment, prior retention and candidate overrides explicitly.

## 2026-11-01 — 0.6.6 search-initialized full-state RL

- Add a full-public-tree actor/critic with a frozen-policy prior, expert soft
  targets, terminal-value/component initialization and complete-game PPO.
- Preserve complete trajectories, exclude truncated returns, audit behavior
  likelihoods and publish immutable checkpoints for a separate CPU evaluator.
- Support bounded deadlines, exact optimizer/RNG recovery and asynchronous new
  teacher data; keep legacy models and game rules unchanged.

## 2026-11-01 — publish V1.7.2 paired search references

- Publish all-family 30/180/900-second comparisons, targeted continuation and
  conservative-selection diagnoses, and a matched Harmonies own-score anchor.
  Preserve original records and replacement provenance; no new RL was trained.
- Link full per-game results, uncertainty, actual resource costs and method
  limitations from the README. Keep frozen-model specs, trajectories and private
  launch records in ignored local artifacts.
- Bound the executable rich-input policy to one PyTorch CPU thread and verify
  the existing model roundtrip, context/gradient and search-budget checks.

## 2026-11-01 — keep measured search decisions within the game budget

- Reserve up to two seconds (at most 2% of the budget) for finishing in-flight
  calls and subsequent cheap fallbacks, rather than spend the entire wall limit
  in simulations. Keep actual time measurements unmodified.
- Explicitly mark over-budget completed games as budget_exceeded in new runs.
  Repeat observed over-budget pilot games and preserve original evidence.

## 2026-11-01 — paired uncertainty gate for rollout policy improvement

- Preserve the frozen RL action unless an alternative's paired estimated gain
  exceeds a configurable multiple of its paired standard error (at least four
  complete rounds). Default zero preserves the original search comparison.
- Store paired gains/errors with candidate targets; expose the gate in immutable
  run configuration and reject aggregation across different objectives/gates.
- Add deterministic checks for noisy, consistent and undersampled comparisons.
  This is an empirical decision rule, not a formal non-regression guarantee.

## 2026-11-01 — preserve publicly revealed Dominion reactions in beliefs

- Match the engine's public `reveal` event when a Moat is shown, retaining its
  known hand membership through sampled worlds and subsequent public moves.
- Add a reachable 252-action replay regression and repeated hidden-world checks.
  This changes search beliefs only, not actual rules or player observations.
- Archive the earlier Dominion comparison and repeat its portfolio/RL-continuation
  panels under the corrected sampler before reporting final comparisons.

## 2026-11-01 — search continuation diagnosis and complete denominators

- Add explicit portfolio, retained-RL-only and domain-expert continuation modes
  without changing candidates, game rules or cumulative decision budgets.
- Keep missing scheduled games in reports and reject aggregation of different
  continuation modes in one experiment root.
- After early long-budget results, prepare a paired continuation diagnosis for
  four games where the portfolio reference trails RL; preserve the original run.

## 2026-11-01 — equivalent rich-input cache and measured costs

- Reuse unchanged public fields, exactly matching appended history prefixes and
  bounded repeated-action encodings; reject mutated prefixes and reset caches
  by content. Reference-array equality remains checked across all 16 families.
- Publish single-core transition/encoding measurements, explicitly separating
  kernel speedups from whole-game performance and richer-input overhead.
- Verify 21 rich-interface tests and 16 remote timing/equivalence jobs; running
  search comparisons continue from their previously frozen source snapshot.

## 2026-11-01 — 0.6.5 public inputs and terminal search reference

- Preserve complete player-visible state, action fields and public rule catalogs
  for all 16 qualified families; add contextual ragged actor/critic, independent
  checkpoint schema and executable policy interface without retraining old bots.
- Add hidden-world resampling, equivalent internal simulation and budgeted
  terminal rollout, retaining domain heuristics and frozen RL proposals.
- Add resumable CPU experiment jobs, paired-seat development selection, complete
  trajectories/candidate targets and explicit scoreless-race handling.
- Keep rules, public information rights, official scores and legacy artifacts
  unchanged; no new RL training or strength promotion is part of this release.

## 2026-11-01 — Harmonies retrospective and family policy information audit

- Reconstruct matched imitation/random-init PPO controls and distinguish verified
  full-game gains from local skill improvements and unisolated historical changes.
- Audit all 16 qualified families' player observations, candidate features and
  actual opponent panels; identify compact-input limitations and the absence of
  online multi-step search from the current comparison panels.
- Record bounded reachable-state diagnostics, 28 passing targeted regressions,
  and per-game input repairs and stronger-search reference designs. No game rules,
  active experiments, model formats or deployed policies change in this review.

## 2026-11-01 — reward-intervention launch verification

- Complete six two-update CUDA smoke conditions with identical first-batch
  game/action evidence, then launch all 46 bounded conditions across 16 games.
- Verify live CUDA preflights, initial formal updates and physical-core affinity;
  enable deadline-bounded resource observation and paired development reporting.
- Preserve private allocation records and all generated artifacts outside Git;
  no strength improvement or production promotion is claimed at launch.

## 2026-11-01 — 0.6.4 terminal auxiliary supervision pilots

- Add optional score/component heads to the common candidate actor-critic,
  preserving legacy checkpoint loading and zero-coefficient PPO behavior.
- Calibrate masked terminal targets from prior training trajectories only;
  distinguish win-only, auxiliary-only and explicitly mixed actor objectives.
- Add fixed-opponent matched preparation, compact label transport, exact recovery,
  actor/critic diagnostics and paired development reports across qualified games.
- Support smaller physical-core slots for bounded parallel remote pilots while
  retaining half-host quotas, fresh GPU checks and existing-process protections.
- Require fully completed evaluation panels before cross-condition statistics;
  equal partial subsets must not appear as complete paired comparisons.

## 2026-11-01 — reward-signal literature evidence

- Record primary-source evidence on terminal outcomes, point payoffs, score
  increments, auxiliary predictions and round-level reward attribution in games.
- Separate RL, search and CFR examples, document objective tradeoffs and provide
  a literature index/BibTeX plus proposed controlled tests. No training or rule
  changes are included in this documentation update.

## 2026-11-01 — optimized pilot recovery verification

- Resume all 32 interrupted common-method A/B pilots from preserved model,
  optimizer, RNG and opponent-pool checkpoints using frozen 0.6.3 source.
  Keep original remaining budgets, including recovery preparation time.
- Start bounded read-only resource observers and preserve predecessor-to-resume
  report links. Publish the recovery record separately from learning results.

## 2026-11-01 — 0.6.3 family sampling optimization and budgeted recovery

- Profile all 16 qualified environments. Replace repeated Python deep copies of
  builtin game data with equivalent in-process C serialization copies; preserve
  complete histories, snapshot rollback, aliases, masks and information boundaries.
- Accelerate legal-action checks without weakening JSON type matching. Reuse
  observation-local Cascadia features and existing Harmonies observations.
- Add equivalent Harmonies bitset scoring plus an optional explicitly built,
  checksum-pinned C++ public-feature kernel. Original transitions/RNG remain intact.
- Provide fully warmed paired GPU sampler benchmarks with complete trajectory,
  post-update model and Adam-state equality gates, plus CPU/memory accounting.
- Extend budget-preserving recovery with pinned native artifacts and chained
  reports. Add read-only periodic resource observation with resume-aware counters.

## 2026-11-01 — 0.6.2 lossless sampling/storage pipeline

- Buffer JSON encoding/compression, archive full episodes in CPU actors, and
  send compact PPO records plus compressed bytes to the learner. Read both old
  and new trajectory formats without dropping public observations or outcomes.
- Replace worker-wave barriers with bounded rolling dispatch while preserving
  job order, seeds and learner updates. Store immutable training context once.
- Add cooperative pause requests and explicit remaining-budget resume preparation
  in new directories. Preserve committed checkpoints on partial-update failures.
- Verify identical trajectories and exact GPU model updates on paired replay:
  representative batch speedups are 2.16–3.30x, excluding validation/checkpoint
  work. Original pilot jobs remain paused; no performance claim for all games.

## 2026-11-01 — 0.6.1 scoreless-race evaluation and bounded repair

- Preserve null victory-point scores in race games (Machi Koro and El Dorado)
  while still reporting their actual win outcomes. Fix an initial-panel
  aggregation error without changing rewards, rules or model parameters.
- Allow explicit nonoverlapping CPU slots for failed-job repair and preserve
  the original absolute experiment deadline; prior logs and checkpoints remain.
- Add a regression covering scoreless outcomes and policy-time aggregation.
- Verify 56 focused evaluator, policy and race-game tests; repair slots retain
  process-tree ownership checks before sharing an already allocated GPU.
- Launch all 32 bounded A/B tasks and verify actual CUDA updates and recovery.
  Publish the experiment-start record without internal infrastructure details
  or claims about final learning results.

## 2026-11-01 — 0.6.0 common historical-opponent PPO pilot

- Add one common terminal-win PPO runner for all 16 qualified family games,
  including Harmonies. Preserve compatible parent checkpoints and initialize
  a common heuristic-prior network when no compatible parent exists.
- Add frozen opponent sampling, decayed training-only win statistics, bounded
  active-pool selection, paired fixed-panel evaluation and complete compressed
  learner trajectories. Preserve incomplete outcomes and all prior bot artifacts.
- Save optimizer/RNG/pool recovery state, validate real updates and behavior
  likelihoods, isolate run/phase seeds and bound remote worker dispatch by time.
- Add a private-plan remote launcher with physical-core quotas and fresh GPU
  checks. Document the one-hour A/B pilot and its comparison limitations.
- Validate 519 family tests and a complete two-update runner smoke experiment.

## 2026-11-01 — V1.6.0 frozen family delivery

- Deliver 17 fixed original two-player implementations and a portable 80-bot
  pool. Keep Five Tribes explicitly research-only; 15 games have newly developed
  learned policies and Harmonies reuses its existing model.
- Complete independent 512-seed, swapped-seat confirmation for all 16 selected
  pools. Preserve unknown rule outcomes and runtime truncations in denominators;
  development selections remain frozen before confirmation.
- Verify the 0.5.2 wheel from runtime commit `6bcb711` outside the source tree:
  all 17 environments restore and all 80 actual bots load and execute legal
  actions. Validate moved paths, pinned checksums and tamper rejection.
- Publish methods, results and copyable delivery instructions. Preserve raw
  experiments and model artifacts outside Git; document incomplete trajectory
  recording and the distinction between trained policies and local heuristics.

## 2026-10-31 — 0.5.2 policy repetition handling and evaluation I/O

- Add an explicit, portable New World bot guard for repeated public turn states.
  Preserve original first-visit decisions and the unguarded policies; legal moves,
  game rules and existing model parameters remain unchanged. No termination
  guarantee is implied.
- Summarize evaluation attempts from the writer's persisted in-memory mirror.
  Keep per-attempt atomic records and complete disk-based recovery, avoiding a
  redundant final scan of thousands of files on shared storage.
- Document the retained Harmonies engine's candidate-order boundary under sorted
  JSON snapshots; equal action sequences still reproduce full game state.
- Verify the integrated runtime with 512 passing family tests, including failed
  persistence cleanup, recovery and guarded-model package round trips.

## 2026-10-31 — 0.5.1 forced-pass boundary corrections

- Long-run audits expose rare Splendor/Gizmos states with no normal main action.
  Adopt documented, attributed rulings only for that boundary; disclose reserved
  cards in Splendor and preserve ordinary end-turn semantics in Gizmos. Upgrade
  each game to rules version 2 and keep mutual stalemates externally truncated.
- Add a narrow, audited rules-1-to-2 weight-copy tool. Preserve source model SHA,
  exact tensor/prior values and original experiment data; require new development
  evaluation and use fresh optimizer/rollout directories for continuation.
- Publish source grades, real failing-case regressions, and explicit coverage
  metadata. The focused engine/policy/migration checks pass 55 tests; the
  complete frozen family suite passes 490 tests.

## 2026-10-31 — 0.5.0 runtime freeze for V1.6.0 confirmation

- Freeze the environment/bot runtime after 478 passing family tests, complete
  invariant sweeps and real package/model portability checks. Publish package
  version 0.5.0; opponent training and untouched final confirmation are still
  running and are not implied complete by this engineering version.
- Choose completed-game recommendations only from frozen development leagues;
  independent confirmation uses 512 fresh environment seeds with swapped seats.

## 2026-10-31 — V1.6.0 controlled throughput variants

- Expose rollout/minibatch and checkpoint-gate sizes in immutable remote plans.
  Larger CPU allocations retain quota/overlap enforcement; the 24-CPU remote
  evaluation smoke completed all eight games.
- Verify retained Harmonies model decisions against the original nonaccelerated
  engine through complete games. Differences in opponent-induced game length
  explain why raw scores across different opponents cannot be directly ranked.

## 2026-10-31 — V1.6.0 verification and recoverable reporting

- Publish frozen-source test, 2,176-game invariant sweep and actual installed-wheel
  evidence, including moved real-model loading. Keep Five Tribes unresolved games
  visible rather than assigning artificial outcomes.
- Expose rules coverage separately from installation and bot selection in the
  machine-readable interface and portable pool metadata.
- Add read-only result/resource reports with explicit uncertain process liveness,
  preserved incomplete denominators, streaming large-trajectory record counts,
  and allocation interval bounds rather than invented busy utilization.
- Allow larger contiguous CPU allocations for evaluation while retaining the
  half-host limit and overlap checks; default training allocations remain eight.

## 2026-10-31 — V1.6.0 portable bot pools and explicit cycle prevention

- Expose per-decision engine validation, public trajectory recording and external
  match caps in remote evaluation plans, using the existing frozen evaluator.
- Diagnose two Targi timeouts as the same legal 1:1 trade cycle. Add an explicit
  public-history decision guard and preserve its identity in CEM artifacts; old
  bots and game rules remain unchanged. The guarded candidate completes all 12
  replay games, preserving the 10 previously complete outcomes.
- Preserve Jaipur's unresolved exact round ties after reproducing both observed
  cases and checking three official rulebooks; add real-case regressions.
- Add portable development-selected bot pools with copied models, relative paths,
  integrity checks and explicit retained/research roles. Confirmation cannot
  substitute for development provenance or silently change a selected model.

## 2026-10-31 — V1.6.0 configuration guide and paired development evidence

- Document all 17 fixed configurations in Chinese, including source/ruling
  boundaries and the distinction between official scores and training rewards.
- Publish a timestamped, frozen common-seed development snapshot. Keep incomplete
  outcomes in denominators and preserve per-seed confidence intervals; this is
  not final confirmation or a claim that every learned bot improves.
- Continue selected games from retained models or learned CEM priors in separate
  remote runs; earlier models and measurements remain unchanged.

## 2026-10-31 — V1.6.0 complete source family and frozen evaluations

- Add the complete classic Stone Age duo engine and original component catalog.
  All 17 requested game modules now exist; Five Tribes remains a research setting
  with explicitly unresolved original-rule edges, and other scope/ruling limits
  remain documented per game. Module availability does not imply exhaustive rules.
- Add frozen paired leagues, seed-cluster confidence intervals, source/model
  archives, per-attempt recovery, explicit incomplete denominators, and separate
  development/confirmation phases. Remote evaluation uses isolated CPU slots.
- Support portable relative model paths and SHA checks. Validate a built wheel
  including every component file and run installed-package reset/step checks.
  The declared isolated build dependencies are required; the old training Python's
  bundled setuptools is insufficient for a no-isolation wheel build.
- Replace arithmetic seed ranges with disjoint bit partitions before long runs
  could cross into validation ranges. Gracefully stop and preserve the three
  continuation jobs at updates 613/757/681; original 512-update jobs remain valid.
  New continuation directories use the corrected seed scheme.

## 2026-10-31 — V1.6.0 fourth environment batch and continued learning

- Add official fixed Cascadia, Targi and Century: A New World settings, original
  catalogs and complete rule/replay/information-boundary tests. Apply verified
  Five Tribes designer rulings in rules v2 while retaining two unresolved edges.
- Support warm-started neural continuation, explicit return/entropy/prior/self-play
  parameters, and balanced seat allocation in the full-game rollout batch.
  A real warm-start/undiscounted-return smoke run verifies the new path.
- Extend remote launch plans to these continuation parameters. Frozen per-run
  code and previous checkpoints remain intact for reproducibility.

## 2026-10-31 — V1.6.0 third environment batch and cluster execution

- Add original El Dorado first route, Gizmos complete catalog, and the documented
  fixed standard Calico size-cat configuration, with component-source evidence
  and per-game transition, privacy, replay and complete-game tests.
- Add an executable family listing/match CLI and checked SSH job launcher using
  immutable code, fresh resource checks, disjoint CPU affinity, named tmux jobs
  and the absolute experiment deadline. Private host maps remain outside Git.
- Eight independent GPU PPO jobs have completed real training updates, alongside
  CPU policy-search jobs. This records execution, not a promotion of every model.
- Preserve the full Five Tribes research engine separately with explicit unresolved
  bankruptcy/djinn boundaries; do not certify it as a complete benchmark setting.
  The generic runner counts both unresolved-outcome formats as incomplete.
- Expose the retained Harmonies duo RL model through the family policy interface,
  with game/schema and optional checksum validation and isolated planner memory.

## 2026-10-31 — V1.6.0 second environment batch and GPU learner

- Add official Dominion First Game, Century: Spice Road, and Toy Battle Castle
  Field introductory configurations; document the latter's publisher-authorized
  omission of special-base powers while retaining all troop powers.
- Add a public candidate actor-critic with heuristic priors, separate seat-return
  chains, full-game PPO, paired checkpoint gates and atomic resume artifacts.
  CPU simulation feeds GPU minibatch optimization; no claim of GPU-only rollouts.
- Verify variable legal-action padding, gradients, returns, artifact identity,
  and a real two-update CUDA Jaipur run with finite losses and complete games.
  Completed confirmation runs cannot silently continue training with stale scores.

## 2026-10-31 — 0.5.0.dev1 / V1.6.0 first environment batch

- Add fixed original two-player Jaipur, Machi Koro, Patchwork, Clever and Splendor,
  with authentic component catalogs, source evidence and per-game rule tests.
  Explicitly document unresolved Jaipur full ties and the provisional Machi Koro
  newly purchased amusement-park interpretation.
- Adapt the existing accelerated Harmonies duo engine to the shared family API;
  preserve its original transitions and retained RL/search artifacts.
- Add observation-only random/heuristic/linear policies, complete/incomplete match
  accounting, and resumable parallel cross-entropy policy search. Development and
  confirmation seeds are disjoint; all candidate matches remain auditable.
- Package game data in distributions. Family rule/runner tests and a real small
  Jaipur population-search run pass. This is rolling development, not completion
  of all 17 environments or a claim of trained-bot superiority.

## 2026-10-31 — V1.6.0 development contract

- Begin the fixed-setting two-player game family with a shared observation,
  action, terminal-outcome and private replay contract. Existing Harmonies
  policies remain unchanged; this foundation does not declare new games ready.
- Verify atomic invalid/failed actions, RNG replay and terminal rewards; document
  data provenance, per-game acceptance gates and rolling bot development.

## 2026-10-31 — V1.5.1 / 0.4.39 stage closure

- Save the completed Harmonies task and guided strategy exploration as the
  research-version snapshot `v1.5.1`, retaining package version 0.4.39.
- Add a stage summary linking environment capabilities, retained experiments,
  direct assistant play, reproducibility boundaries and unresolved findings.
- Record the local-only handling of private service integration in repository
  instructions. This update changes documentation only; no new experiment.

## 2026-10-27 — 0.4.39 / V151 direct assistant play

- Add a recoverable public-observation CLI for explicit assistant moves against
  the frozen UI RL opponent. Preserve accepted action prefixes, rejected commands,
  per-game opponent planner state and revision checks; reject cross-turn batches.
- Complete all 16 predeclared games. Replay 1,486 legal actions, reproduce all
  473 opponent decisions from the frozen weights, and verify exact final states.
- Publish per-game results, score components, tie-break handling and replay commands.
  Keep generated sessions and weights outside Git. Five focused checks pass.
- Align package metadata and runtime version at 0.4.39; no new training run.

## 2026-10-26 — V150 completed primary evaluation and partial failure report

- Publish 23-round results and the complete frozen128-environment/both-seat
  confirmation:1280 audited games. Verify paired keys, natural terminals and timing.
- Record the0.1s secondary-panel signal/IPC failure and top-level report omission;
  preserve original artifacts and use the intact primary summary for conclusions.
- Report69 fits, GPU0/CPU execution split and resource accounting; no budget renewal,
  baseline promotion or claim of a pure-RL actor improvement.

## 2026-10-26 — V150 a226 GPU0 launch verified

- Freeze973e7a2 and launch the authorized window at15:18:52CST on a226; retain
  original22:34:23 deadline. GPU whitelist is[0], CPU allocation32–81.
- Verify continued progress through audited data,370sibling groups, three actual
  GPU0 fits and paired game screening. All sampled process threads stay pinned.
- Publish session/log/source/resume pointers; no claim of final gameplay gain.

## 2026-10-26 — 0.4.38 / V150 eight-hour component and ranking loop

- Add audited terrain/animal MC targets, separate public-sibling habitat ranking
  labels, frozen-prior residual heads, exact optimizer/RNG recovery and device gates.
- Reuse existing game audit and bounded planner through explicit injectable value
  factories; increase V150 return reserve and record child/parent timing separately.
- Add result-driven paired screening/expansion, preserved score/animal candidates,
  fresh training feedback and frozen final confirmation under one8h deadline.
- Limit a226 to50physical CPU slots; use authorized idle GPU0 per fit or train on
  CPU when all cards are occupied. Save original source/config/resources for resume.
- Pass30V150/V149/V148 checks plus the GPU-allowlist check; real a226A100 gradients,
  exact same-device recovery and portable weights pass. Both-seat full-game CPU
  preflights pass replay/timing audits before the overnight launch.

## 2026-10-26 — V149 bounded trial results

- Publish both paired evaluations and one completed feedback cycle:736games,
  audited trajectories, frozen sources, saved value checkpoints and resource receipts.
- Report one observed0.1s rollout timing failure (0.1365s); preserve it in the
  results and do not promote an unverified planner. All own experiment processes exited.

## 2026-10-26 — 0.4.37 / V149 planner feedback cycle

- Add one recoverable planner-data/value-refit/evaluation cycle under the original
  parent deadline. Collect new training seeds and preserve every evaluation panel.
- Replay/audit real remaining returns, encode value-only rows without fabricated
  action targets, hold out whole environments, and compare updates against parents.
- Recheck idle GPU capacity before each fitting subprocess, including after CPU
  collection. Use another idle GPU on the same authorized host when the preferred
  card becomes occupied, recording its ID per job. Never share/preempt occupied GPUs.
- 25 focused V149/V148 checks pass. Preserve old models; no automatic promotion.

## 2026-10-26 — 0.4.36 / V149 value-guided per-decision planning

- Reuse exact duo games and V148 value fitting; add a value-only forward matching
  the original FP64 critic, single-teacher data selection and archived-Q diagnostics.
- Compare matched roots with one-step, two-step, turn-cutoff and terminal evaluations
  at0.1/1s per actual decision; retain original own-score target and public futures.
- Add parent-owned deadlines with resident CPU workers, buffered timeout-safe IPC,
  legal fallback and suspension between calls. Include child CPU time and all latency excess.
- Add frozen-source, recoverable a227 single-GPU pilot with half-host CPU checks,
  paired4/fresh16 development panels, original-deadline guard and scoped cleanup.
- All24 focused V149/V148 checks pass; full-game0.1s resident checks return within
  budget. Formal launch/results are recorded separately.

## 2026-10-26 — 0.4.35 / human versus learned duo policy

- Add a minimal two-player browser page with both boards, shared markets,
  legal token/animal placement and human first/second-seat selection.
- Load the retained V147 `r2_continue` actor on one CPU thread, verify its SHA256,
  and automatically play only the computer's turns using the existing duo engine.
- Reuse the `serve` command; keep solo pages unchanged. No search, training,
  game saves or trajectory exports are added to the duo page.
- Document the launch command and VS Code port forwarding. Verify both seats
  through complete games with the real weights and reference-engine parity tests.

## 2026-10-24 — V148 authorized ten-hour launch

- Start new immutable02:03:40–12:03:40CST window on b35/a226, frozen at published
  f9ea6d2/sourcea072bfcb; preserve prior windows and all earlier artifacts.
- Recheck half-node CPU limits and authorized a226GPU0–3; all four realA100
  gradient/exact-resume/portable/full-game gates pass on the launch snapshot.
- Complete two1200-step value initializations and hand off the eligible leaf
  evaluator to the first40 paired matches, including32 bounded900s searches.
- Add read-only live process/all-thread/device/provenance audit and publish
  repeatable run/session/log/deadline pointers. No completed search gain claimed.

## 2026-10-24 — 0.4.34 / V148 public MCTS and search-policy learning

- Add exact-duo public-outcome MCTS, progressively widened legal candidates,
  fixed-policy opponent handling, cumulative900s decision accounting and complete-only backups.
- Archive real root visits separately from legacy expert actions and unsearched
  fallbacks; replay masks, public planners and true remaining own-score returns.
- Add standalone policy/value learning, parent-KL variants, exact optimizer/RNG
  recovery, portable policies and separately gated score-value leaf artifacts.
- Reuse existing CPU/GPU schedulers for paired search, train-data handoff, learned
  priors returning to search and separate512-environment pure-model confirmation.
- New windows require explicit start/duration; no expired V147 budget renewal.
  Restrict mixed jobs to a226GPU0–3 and <=half physical CPUs on every host.
- Related53 CPU checks pass; actualA100 gradient/restore/export/full-game and
  four-update fit gates pass. Fix the small-gate inherited13-worker configuration.
  Six bounded b35 calibration games pass; no900s strength result or long launch claimed.
- Final13 V148 checks additionally cover value-leaf backup and resuming with
  retained old failure records; preserve cumulative controller costs on recovery.

## 2026-10-23 — V147.1 verified independent PPO and continuing search

- Publish4f9fac3 and verify upstream SHA; launch learning_b with frozen source
  3dba189b and the original19:08 deadline, while original b35 source726d6f76 continues.
- Re-pass all four actualA100 expert/PPO/exact-resume gates, then retain the
  cautious600-step animal-skill checkpoint separately from the total-score parent.
- Observe four distinct PPO arms beyond4 complete batches with nonzero updates;
  audit all-thread57-core ownership and actual authorizedGPU0–3 assignment.
- Independently replay32 first-batch matches/3636 actions. Both active campaigns
  have no failed jobs at09:47; no partial search panel or final-model gain claimed.
- Preserve first attempt15-batch checkpoints and costs; publish repeatable launch,
  recovery, source and deadline evidence without committing generated artifacts.

## 2026-10-23 — 0.4.33 / V147.1 retain complementary imitation skills

- Actual first-run four-A100 gates passed: expert gradients, whole-game PPO,
  exact next-update restoration, frozen-opponent and portable weight parity.
- First four BC initializations all selected the original parent on total-score
  development, creating a duplicate pure-PPO start. Preserve this negative result.
- Retain an animal-skill checkpoint under a bounded total-score deficit for PPO
  recovery, separately from the overall champion; use a distinct exploration arm
  if no complementary skill exists. Never call the weaker BC skill an improvement.
- Safely stop only the verified learning controller, preserve all checkpoints,
  and prepare learning_b inside the SAME19:08 deadline. Frozen b35 search continues.
- Combined learning cost references the stopped first attempt; no old data or
  weights deleted, no other GPU jobs touched, no new budget window.
- Targeted16 tests passed in30.03s; two focused complementary-checkpoint/choice
  tests passed in13.86s (overlapping coverage, not an additional18-test claim).

## 2026-10-23 — 0.4.32 / V147 search-to-RL exploration

- Add public-only space/stack/terrain/horizon search continuations, paired
  result-driven panels, retained-teacher fallback and train-only trajectory generation.
- Reconstruct real V146/V147 expert games with independent replay, two planners,
  native feature/mask alignment and explicit candidate-Q versus actual-MC targets.
- Add full-game-selected BC initialization and separate expert auxiliary updates
  after complete-game PPO; reuse existing native sampler and safe resume lifecycle.
- Parameterize the old trainer's training-seed namespace and worker/search hooks
  without changing defaults; keep V145 portable inference ABI and old frozen runs.
- Add a new immutable09:08–19:08 window, separate CPU/GPU campaigns, half-node
  CPU limits, four authorized independent GPUs, deadline guardians and512 confirmation.
- Implementation and protocol only at this entry; actual validation/launch evidence
  is recorded separately after checks, without predicting research gains.
- Related CPU regression111 passed/one old CUDA-only skip in169.74s; explicit
  on-device expert-gradient/PPO/exact-resume gates remain mandatory at launch.

## 2026-10-23 — V146 frozen launch and CPU ownership audit

- Publish implementation019d547 and verify GitHub branch SHA, then start the
  b35 frozen campaign with the exact mature-model preflight source/config.
- Verify16 complete/replayed model/habitat controls and16 progressing900-second
  search games, no failed games at the snapshot; do not report partial scores.
- Add a read-only live-worker/thread-affinity audit, using the controller CPU;
  verify17 currently active physical cores within the33-core allocation/half-node cap.
- Record run/session/source/deadline and remaining teacher/data gates. No new
  GPU training or teacher improvement is claimed at launch.

## 2026-10-23 — 0.4.31 / V1.4.6 official-duo search teacher

- Safely stop V145 through its verified controller; retain and hash-check all
  interrupted round2 latest/final/best checkpoints and the completed first round.
- Adapt terrain/habitat ranking to five-slot official duo; branch only through
  the real duo simulator, with public future resampling and isolated planner state.
- Batch CPU model continuations, compare habitat/model terminal rollouts under
  cumulative900-second focal budgets, and archive/replay all real actions/returns.
- Add frozen-source paired4/new16 gating, conditional48 train-only demonstrations,
  half-node CPU/shared-lock checks, per-game/global watchdogs and complete-game resume.
- Preserve original09:16 deadline; b35 CPU only, no new GPU allocation. Strong
  teacher and new learned-model gains remain empirical questions, not release claims.
- Initial related regression109 passed/one CUDA-only skip; mature b35 preflight
  verifies126-action policy parity and a six-candidate730-step terminal round.
- Final targeted49 passed, including actual child games, shared-lock exclusion,
  no-new-work resume and rejection of corrupt public observations/result metadata.
- Synchronize public package version with the research release; old frozen runs
  remain self-contained and unchanged.

## 2026-10-23 — V145 actual CUDA, replay and autonomous launch verification

- All four logical slots pass real-A100 gates on authorized GPU3: exact warm
  start, both-seat/current-only roles, raw/shaped reward replay, stationary
  opponent integrity, portable export and exact next-update SIL restoration.
- Verify four formal jobs beyond30 batches and identical new development
  baseline86.5586/animals14.0547; early fixed-opponent signal is not confirmation.
- Independently replay512 archived matches/63,050 actions/640 learning paths;
  audit57-core affinity and actual GPU3 ownership with a reusable read-only script.
- Record frozen source, stage deadlines and original09:16 stop. Three-round
  adaptive learning and final512 confirmation remain ongoing background work.

## 2026-10-23 — V145 safe shared-GPU resource adaptation

- Original four-device startup safely refused newly busy GPUs0–2; no other
  process was stopped and no V145 CUDA/training work ran in that attempt.
- Explicitly map four independent experiment slots onto idle authorized GPU3,
  retain57 CPU cores and the same09:16 deadline in a new preserved run directory.
- Account physical GPU time by union of occupied intervals per UUID, report
  logical slot time separately, and validate shared-slot authorization explicitly.
- Re-run all14 V145 tests including shared-device accounting: passed in55.47s.

## 2026-10-23 — 0.4.30 / V1.4.5 official-duo animal-skill learning

- Reuse V144.1 persistent evaluation/recovery lifecycle through explicit trainer
  hooks, keeping old schemas/default behavior and portable models intact.
- Add stationary official-duo opponent variants, public owned-animal potential
  differences with exact raw-return conservation, and bounded own-replay SIL.
- Archive raw/shaped rewards and MC targets, independently reconstruct plans
  during replay, and retain replay chunks/RNG for exact same-trial restoration.
- Add development-driven combine/ablate/credit/exploration rounds, prefix/card
  diagnostics, fixed-parent paired confirmation and bounded four-GPU campaign.
- Preserve all previous sources/artifacts; no rule change or improvement claim
  before actual evaluation. New01:16–09:16 Beijing window includes verification.
- Relevant CPU regression100 passed/one legacy CUDA skip, including backward
  V144 behavior, potential/replay recovery and small real round-to-confirmation.

## 2026-10-23 — 0.4.29 / V1.4.4.1 evaluation and recovery repair

- Reuse completed environment pools for greedy evaluation; preserve reference
  trajectories/RNG, add typed worker diagnostics and bounded group cleanup.
- Checkpoint complete PPO updates before evaluation, resume pending evaluation
  without duplicate updates/curve rows, and promptly export best portable policies.
- Retry failed jobs immediately on their original resource slots while healthy
  peers continue, retaining attempt limits and original absolute deadlines.
- Add worker/controller/checkpoint failure injection, bounded real-A100 checks
  and same-parent per-turn/card-visibility diagnostics; preserve old failed runs.
- Verify87 relevant tests, one legacy CUDA skip, plus real-A10020-panel pool
  reuse/parity, injected timeout recovery and exact next-update restoration.
- Close the stale V144 launch status honestly: r2 incomplete, no r3/final512,
  no silent budget renewal or new best-model claim.

## 2026-10-22 — V144 real-CUDA and background iteration launch evidence

- Four actual A100 gates pass: score/margin rewards, full-return and diverse-role
  collection, actor/context updates, portable policies and exact next-update restore.
- Verify common initial score80.25/animals9.6406 against two fixed opponents;
  replay512 matches/62,036 actions with1,024 learner trajectories and aligned seeds.
- Audit actual57-core and first-four-GPU ownership; all four formal trials exceed
  21 PPO batches. Record frozen source and unchanged22:59 Beijing absolute deadline.
- Preserve outcome boundaries: three-round adaptive selection and independent512
  confirmation remain background work, not an already achieved score improvement.

## 2026-10-22 — 0.4.28 / V1.4.4 own-score autonomous duo exploration

- Version score rewards AND score checkpoint selection together; retain V143
  margin-only defaults and reuse its accelerated both-seat collection/PPO.
- Add immutable two-opponent, paired-seat development/confirmation evaluation,
  own-score/history/full-return variants and result-driven three-round choices.
- Keep all policies/traces, exact same-trial resume, weight-only warm starts,
  fixed eight-hour deadline, bounded retry and four-GPU/57-core ownership.
- Preserve stopped V143 checkpoints and export its development-selected frozen
  reference; no game rules, raw scoring, information permissions or sealed tests changed.

## 2026-10-22 — V143 real-CUDA self-battle and launch evidence

- All four mature-weight A100 gates pass: full-game transfer error0, both-seat
  learning, historical-role exclusion, frozen-opponent integrity and exact resume.
- Record official initial self-battle256 matches:79.4883 score/8.7461 animals;
  explicitly retain the curriculum-to-duo gap instead of claiming116.70 transfers.
- Replay512 real archived matches/62,202 actions with1,024 learner trajectories;
  audit57-core/first-four-GPU bounds and actual updates beyond21 batches each.
- Record immutable source, original18:45:23 Beijing deadline and recovery paths;
  independent confirmation and cross-method battles remain pending in background.


## 2026-10-22 — 0.4.27 / V1.4.3 official-duo transfer and self-play

- Preserve V142 own-view logits at initialization; add zero-output trainable
  public-opponent residual without changing official duo rules or information.
- Reuse accelerated official-duo pool and PPO; train both current-policy seats
  on separate complete-game trajectories and exclude historical-policy actions.
- Add current/current and current/history replicas, exact recovery, replayable
  full traces, paired-seat evaluation and post-selection cross-method battles.
- Add CPU/real-CUDA gates and bounded four-GPU/57-core campaign with original
  absolute-deadline resume. Old environments, models and sealed tests unchanged.


## 2026-10-22 — V142 actual-device launch verification

- Four A100 actor/context-update and exact-next-update gates passed; behavior
  ratios match within7.11e-15. Replay512 archived games/36,746 actions exactly.
- Record common initial128 score/animal/turn/token comparison before formal PPO;
  four independent jobs each exceed23 real batches with ratio errors below4e-14.
- Audit57 physical CPU cores and GPU0–3 only; frozen source and new absolute
  12:16:44 Beijing deadline preserved. Publish recovery/status pointers and
  distinguish initial/early development observations from pending confirmation.


## 2026-10-22 — 0.4.26 / V1.4.2 own-score random-market curriculum

- Add separate five-slot,13-own-turn random-market environment with no opponent
  board/score; retain original solo/duo rules and reuse terrain/animal transitions.
- Reuse bitsets, native features, shared-memory collection and optimized PPO;
  preserve weight compatibility under explicit zero-opponent/new-layout encoding.
- Compare solo/duo warm starts, two replicas each, with fresh Adam and own-score
  development selection. Archive full replayable trajectories and exact resumes.
- Add rule/codec/pool/update/replay tests and four actual-CUDA gates, paired
  initial comparison, fresh confirmation512 and bounded57-core/four-GPU campaign.


## 2026-10-22 — V141 measured speedup and verified continuation

- Four A100 PPO/exact-resume gates passed. Equal-resource128-match/13-worker
  paired collections:9.0466s to5.3057s (1.705x), identical complete greedy paths
  across three panels; mature-weight logits error4.00e-15/gradients2.78e-17.
- Gracefully preserve all four V140 trials atbatch490, migrate full state and
  verify actual continued PPO updates on GPUs0–3 with57 physical CPUs.
- Verify11 new batches per trial (about1.60–1.62x live training throughput),
  behavior-ratio error below4e-14; replay128 new matches/15,578 actions.
- Keep original07:27:07 deadline and all parent artifacts; new runs do not reset
  learning, best-checkpoint selection or the budget. This is a speed result,
  not evidence of improved game scores.

## 2026-10-22 — 0.4.25 / V1.4.1 duo sampling acceleration

- Reuse each public view's representation across actor, gate and context heads;
  batch three encodings and two advice computations without changing weights.
- Group collection by model identity (learner/current share one call), transfer
  features/masks once and fetch action/logp/value together. Preserve role labels.
- Add FP64 forward/gradient and complete-trajectory parity, identity-grouping,
  exact-resume and full-state migration tests; actual A100 paired speed gate.
- Continue in new frozen-source runs with preserved Adam, opponent pool, RNG,
  best checkpoint, counters and original deadline. Sampling random draw order
  changes across versions; only same-version resume is claimed bit-exact.

## 2026-10-22 — V140 launch verification and artifact handoff

- Record four actual A100 mature-parent CUDA update/exact-resume gates, matching
  behavior probabilities, real PPO progress and57-core affinity audit.
- Replay128 archived matches/15,280 real actions independently. Record the frozen
  initial paired-seat baseline and absolute07:27:07 campaign deadline.
- Publish source+solo-weight bundle pointer and digest; outputs remain local,
  and ongoing training is not reported as a completed confirmation result.

## 2026-10-22 — 0.4.24 / V1.4.0 two-player environment and baseline

- Implement separate official duo-A/base32 rules: shared five-slot markets,
  equal-turn final round, animal-count ties; preserve all solo mechanics.
- Reuse bitset geometry, native batch features and shared-memory workers.
  Explicit244-action/4865-feature layout represents both boards and all markets.
- Add solo skill transfer, per-seat public planning, on-policy competitive PPO,
  lagged/frozen opponents, paired-seat evaluation, portable duo inference and
  replayable complete trajectories. Add actual CUDA/resume gates and bounded
  four-job a226 campaign;57 physical CPUs and only the authorized first4 GPUs.

## 2026-10-22 — 0.4.23 / V1.3.8 portable solo delivery

- Export the development-selected V137 control_a into inference-only FP64
  weights; strict artifact validation, no ancestral data/checkpoint loading.
- Add standard Solver and single-thread timed-runner integration, exact public
  planner/native feature parity tests, committed-source+weight packaging.
- Validate fresh512 games and32 paired single-thread3-second attempts; all32
  finish naturally, zero failures. Preserve old UI pointers and sealed tests.

## 2026-10-22 — 0.4.22 / V1.3.7 closeout and publication

- Publish the accumulated trajectory, own-policy learning and goal-selection
  work through V137; preserve original sources, checkpoints and results locally.
- Update the stale README and implementation status with final paired results,
  incremental costs and explicit portable-export/deployment acceptance gaps.
  No runtime, rule, policy or experiment configuration changes in this closeout.
- Record the user's standing repository instruction to push every completed,
  verified update and check the remote branch SHA. Generated weights and run
  directories are not included in the source publication.

## 2026-10-20 — 0.4.16 trajectory preservation

- Preserve existing actual-game logs in a resumable content-addressed gzip archive
  with per-campaign provenance, split metadata, behavior identity and all outcomes.
  Keep original artifacts, failed attempts and legacy raw evidence intact.
- Add a fail-closed train-only reader: replay the complete episode before returning
  transitions, reject held-out environments and never substitute teacher suggestions
  for student behavior actions or fabricate unknown behavior probabilities.
- Default the shared search episode logger to public pre-observations and record
  exact environment rewards and termination/truncation flags. No rule, scoring,
  policy, RNG, search-budget or training changes.
- Byte/hash verification is separate from game replay. Search-internal rollouts
  are not claimed to be archived; this is a local copy, not an offsite backup.

## 2026-10-20 — 0.4.14 / V1.2.10 persistent teacher-guided PPO

- Add three restartable rounds of student-only roll-in, public-search correction
  and native-collector PPO from the same mature V129 parent. Preserve trained
  critic/Adam and lifetime counters; use paired new RNG streams for the first round.
- Keep PPO-only and static-demonstration controls alongside two persistent
  correction strengths, two seeds each. Teacher returns never become PPO rewards
  or current-policy value targets; all headline evaluation stays model-only.
- Use FP64 NumPy roll-in matching the actual actor, replay-validate every label,
  reject insufficient search samples and forced-only correction datasets.
- Reuse existing frozen CPU watchdogs, GPU packing, resource locks, checkpoint
  and exact-next-update recovery. b35 supplies CPU-only labels; a218 usesGPU0/1,
  four independent jobs/card,66aggregate CPU cores including outer control.
- Preserve all sources/checkpoints/failed preflights and report per-environment
  scores, paired controls, candidate estimates, costs and retained model pointers.
- Verify363regression tests, actual exact-next-update CUDA recovery onGPU0/1,
  and a full three-round cross-host smoke with192labeled games and24completed
  PPO trials. Low-budget smoke scores are not method-selection evidence.


## 2026-10-20 — 0.4.13 / V1.2.9 native sampling continuation

- Package and hash-pin the verified C++ public encoder; batch each worker's live
  observations and skip unused internal reset metadata, preserving original
  transitions, legal actions, scoring, RNG and synchronous PPO semantics.
- Keep reference/fast backends intact. Require explicit native artifact identity;
  no automatic compiler install, silent fallback or fast-math.
- Add guarded interrupted-parent import and remaining stage-time carryover.
  Preserve all eight optimizer/RNG checkpoints and the cumulative10M action goal.
- Extend the frozen two-GPU benchmark with mature-checkpoint imports, exact CUDA
  next-update resume checks and fast/native/native/fast eight-job comparisons.
- Add pool/reset/STOP/equivalence/provenance/PPO/budget regression tests and
  recoverable migration runbook; no game/learning/formal-test changes.
- Verification:355passed/12explicitGPU skips;32actual CUDA benchmark processes
  pass exact-next-update recovery and share identical final model hash. Native
  PPO throughput+25.9%, environment-stage time-41.0% on matched two-card repeats.
- Launch all eight native continuations from6.19M-6.47M actions; verify65-core
  union, four CUDA jobs/card onGPU0/1 and64processes mapping the pinned library.
## 2026-10-20 — V1.2.8 isolated native encoding feasibility

- Keep the launched two-GPU PPO snapshot untouched. Add a standalone single-CPU
  C++ public-feature encoder and train-only matched replay benchmark, not a new
  production environment or learning method. Preserve all1346 float32 features.
- Include Python packing and FFI in timing: encoding4.6–6.6x, fixed-trace full
  environment replay1.65x locally; do not claim an end-to-end PPO speedup.
- Verify all32 cards/counts, complete trajectories, input bounds and isolation;
  record the independent CPU cost, reproducible source copies and compiler flags.
- Document residual reset metadata/packing/synchronization costs and staged
  native-batch integration gates. Full C++ transitions remain unimplemented.

## 2026-10-20 — 0.4.12 / V1.2.8 exact environment acceleration and GPU packing

- Add opt-in fast Harmonies observations, compiled animal predicates, cached
  action maps and environment reuse; preserve original transitions, scoring,
  action order, public information and synchronous PPO sampling semantics.
- Benchmark real matched PPO updates on a218 GPU0/1: identical final model hashes
  across reference/fast, worker counts and packing. Single-job speed improves
  57%; packed eight-job throughput improves31% at121cores or15% at65cores.
- Continue all eight completed V127 trials with model, optimizers, RNG and counters
  preserved; explicit guarded cross-source import, unchanged learning settings,
  new bounded stage and immutable old artifacts. Two GPUs/four trials per GPU.
- Account shared physical GPU occupancy by interval union, preserve separate
  process hours, and include benchmark/preflight/failed-attempt costs once.
- Add engine/encoding/trajectory/PPO/resume/resource checks; verify mature old
  checkpoint continuation and exact-next-update recovery on both target GPUs.

## 2026-10-20 — 0.4.11 / V1.2.7 knowledge-initialized online PPO

- Stop the authorized V126 imitation/search pipeline, preserving teachers, models,
  pilot results and interrupted attempts with their original cost ledger.
- Reuse the masked compact policy and batched public environment pool for genuine
  reward-driven PPO. Import hashed imitation weights; calibrate only the critic
  on own-policy returns, then optimize actor and critic with gamma1/GAE/PPO.
- Add four matched two-seed arms: BC initialization, soft-label initialization,
  fading demonstration auxiliary, and random initialization. Frozen actors are
  explicit controls; all headline evaluation is model-only natural-terminal score.
- Add exact update-boundary optimizer/RNG recovery, finite/legality/ratio gates,
  per-game traces, development curves and separate final paired evaluation.
- Add frozen-source a218 orchestration: eight independent GPU jobs,121 physical
  CPU cores aggregate, shared node lock, bounded task watchdogs and all-attempt costs.

## 2026-10-20 — 0.4.10 / V1.2.6 a218 eight-GPU handoff

- Add host-scoped a218 resource profile,128-core physical allocation ceiling,
  reserved orchestrator core, and enforce b35 CPU-only for new pipeline launches.
- Import completed b35 teachers only after exact cohort, source/plan/split hash,
  natural-terminal and replay checks; carry original costs once without rerunning games.
- Expand first training batch to BC versus conditional-Q ×128/256 hidden ×two
  matched seeds on eight independently validated GPU UUIDs. CUDA-required runs
  fail explicitly if GPUs become unavailable instead of silently running on CPU.
- Preserve frozen original runs; new host/run identity and checkpoint lineage.
  Add host/resource/provenance regression tests and opt-in CUDA training/export/recovery check.

## 2026-10-20 — V1.2.6 immutable child-source inheritance

- Force every later CPU stage to inherit the executing outer pipeline snapshot,
  never a changed worktree; retries still use the validated parent snapshot.
- Add direct regression coverage. Freeze-only full suite321passed/9 CUDA skips;
  final scoped55checks pass. Verify actual calibration child source equals outer.
- Stop only the first waiting V126 orchestrator before any stage began, preserve
  its record, and carry its98.086core-second wait into replacement preflight once.
  V125 experiments remain untouched; replacement run identity ends in `_b`.

## 2026-10-20 — 0.4.9 / V1.2.6 search-guided learning

- Add a frozen, independently bounded teacher -> BC/Q-soft-target students ->
  900-second root/continuation ablations -> student-state relabeling -> retraining
  and fresh-development comparison pipeline. Reuse existing encodings, MLP,
  public simulator, natural-terminal runner, campaign locks/watchdogs and reports.
- Generate new train-only teacher data, replay every labeled transition, split
  by environment, keep unestimated candidate Q masked and continuation-specific.
  Export FP32 NumPy inference and verify agreement with training-time Torch.
- Retain all students and controls; select correction direction by full-budget
  search, never low-budget student scores. No reward/rule changes, formal tests,
  production promotion, value truncation or from-scratch PPO sweep.
- Add resumable model/optimizer/RNG epochs, immutable hashes, per-stage attempts,
  shared CPU reservation guards, conservative resource ledger and live reports.
- b35 GPU authorization received, but every visible idle GPU fails actual CUDA;
  direct system-driver cuInit returns999. Probe again before training and fall
  back to CPU without resetting the driver or interrupting V125 experiments.
- Verification: three complete29-game train-only calibrations, each with3 real
  small-model trainings; final frozen-source calibration has0 failures and
  completed-task resume launches0 jobs. Initial full suite318passed/9 CUDA skips;
  latest scoped47tests and11 focused recovery/GPU-failure/provenance checks pass.
  Concurrent source editing correctly tripped one old provenance gate in a
  second full sweep; its exact frozen-source rerun passes, guard unchanged.

## 2026-10-20 — V1.2.5 retained-policy expanded evaluation

- Freeze five retained policies on the exact historical32-environment/3-search-
  seed development matrix:480900-second games, including rerun original/habitat
  controls. No strategy, game-rule, deployment or formal-test changes.
- Add an explicit b35-only reserve16-physical-cores profile, capped112 and
  requested101cores; preserve the default half-machine guard for every old run.
- Freeze288 historical900-second records from finalized parent/expanded runs,
  verifying ownership, source, rules, job identity and all seed repetitions.
  Embed the snapshot in the new plan; report historical and same-batch contrasts
  separately without treating search repetitions as independent environments.
- Retain bounded task/worker watchdogs, frozen-source recovery and resource
  accounting; validate100-worker concurrency on train, never prune by2s scores.
- Validation:299CPU tests pass/21resource-skipped;26 b35 lifecycle/guard checks
  pass;100/100 train calibration games finish. Launch480 frozen jobs at05:24CST,
  verify100live single-thread workers with exact core bindings; results pending.

## 2026-10-20 — V1.2.5 stage1 completed

- Complete three genuinely adaptive rounds:64/64 natural-terminal games on12
  small-cohort development environments; no confirmation/test or GPU usage.
- Retain mixed roots:117.417 vs original106.833 on the same12 environments,
  9wins/3losses; vs habitat+8.125 on eight shared environments. These are adaptive
  development results, not an optimality or independent-test claim.
- Archive negative continuation/width experiments, retain paired-uncertainty
  selection for follow-up, and preserve separate original/habitat/compiled controls.
- Export4663 aligned decisions; replay all64 trajectories and terminal scores
  exactly. Final CPU regression284passed/21resource-skipped. Record21.343
  conservativeCPUcore-hours including calibration/recovery/local verification.
- Publish concise results and exact recovery/data pointers; all experiment
  processes exited. No production strategy or game-rule changes.

## 2026-10-20 — V1.2.5 round3, driven by round2 results

- Round2 completes24/24 games. Mixed roots116.50 beats original93.50 on this
  four-environment development cohort; portfolio110.75 and terrain finish105.00
  do not beat mixed roots. Exact compilation adds about9.9% simulated steps but
  has no clear score improvement. Small adaptive cohorts are not final test.
- Test broader10-root coverage and a paired-standard-error selection penalty,
  keeping raw terminal-Q estimates separate from heuristic selection targets.
- Use four new development environments104–107,20games/21cores and unchanged
  per-game900-second caps. No low-budget quality pruning or GPU use.
- Replay all44 completed first/second-round games from environment seeds:
  all3173 before/action/after observations and terminal scores match exactly.

## 2026-10-20 — V1.2.5 round2, driven by round1 results

- Round1 completes20/20 games: mixed roots114.00 vs original113.00 and habitat
  103.25 on four paired environments. Animal gains largely trade off terrain;
  simple goal caching adds only0.8% simulated steps. Retain all controls and do
  not claim a reliable advantage from this small selected cohort.
- Add exactly equivalent stack-extension goal compilation, a common-round
  original/habitat continuation portfolio, and a public late-game terrain switch.
- Freeze four fresh development environments100–103, one shared search seed,
  six900-second methods;24workers plus control, no large fixed expansion.
- Verify compiled goals and action rankings against original implementation,
  common-policy-per-round sampling and legal/budgeted play;40 scoped tests pass.

## 2026-10-20 — 0.4.8 / V1.2.5 recovery and aligned demonstrations

- Fix late binding of the optional goal function so existing diagnostic
  monkeypatches retain their original meaning; no policy change in production.
- Add explicit opt-in lifecycle hooks for inheriting completed attempts and
  freezing the exact parent source on recovery. Reject live/corrupt parents,
  changed task identities and pre-recovery drivers; do not silently rerun jobs.
- Export public before/action/after demonstrations with terminal return,
  score-delta return-to-go and candidate uncertainty, retaining source/split IDs.
- Consolidate registered tasks, per-environment results, research decisions and
  deduplicated resource receipts. This is not a fixed strategy-selection script.
- Round1 remains on its immutable0.4.7 snapshot; no hot changes to live workers.

## 2026-10-20 — 0.4.7 / V1.2.5 small-cohort autonomous iteration

- Add isolated 900-second cumulative-game search variants, exact goal-cache
  continuation, interleaved terrain/habitat roots, and resource/terrain-aware goals.
- Retain original/habitat controls and public-only terminal simulation; preserve
  balanced completed rounds, candidate means/variance and per-decision random streams.
- Reuse frozen-source campaign/watchdog and matched reports; each small task gets
  its own deadline, no inherited08:00 or stage-wide compute cap. First screen is
  four environments times one shared search seed, not a large evaluation matrix.
- Add opt-in before/action/after/raw-score-delta traces without changing existing
  episode defaults. Existing policy/episode hooks preserve old callers.
- Research selection and follow-up variants are decided from completed experiments;
  no production promotion, rule change, confirmation/test tuning, or GPU allocation.

## 2026-10-20 — V1.2.4 execution batch b, leave16physicalcores

- Honor the user's expanded CPU allowance:112of128physicalcores including
  controllers, no GPU, unchanged08:00deadline and original1056job identities.
- Drain the old dispatcher at a verified full-worker frontier without killing
  games. Freeze disjoint pending ownership; add48cores, borrow old worker cores
  only after exact-process exit, then transfer the old control core and CPU lock.
- Keep every worker on the existing frozen0.4.6policy source. Freeze/hash the
  independent expansion driver and record process identities, resource intervals,
  inherited costs and all failures. Do not mutate old source/plan/results.
- Mark merged results as mixed-load and report a separately frozen cohort of
  wholly unstarted environments. No new strategy tuning or production promotion.
- Verify4expansion checks, including real worker drain/no duplicate ownership
  and independent cleanup after a deliberately stopped new controller; rerun
  the existing10scoped policy/report checks. Frozen policy hash unchanged.

## 2026-10-20 — 0.4.6 full-game continuation and wall-cost controls

- Reuse the guarded CPU campaign and public-simulator episode runner through
  backward-compatible backend/factory hooks; new V1.2.4 code stays separate.
- Add common-root timed terminal search with complete-round-only evaluation,
  per-decision future streams, identical fallback and explicit partial-round costs.
- Add natural-terminal component/trace accounting, complete paired panels,
  measured-time comparison gates, training-only calibration and bounded tmux runs.
- Reject an overly front-loaded clock allocator on training-only fallback
  telemetry; replace it with public-rollout remaining-length allocation. Preserve
  both calibration snapshots/costs. Final-source calibration14/14 completes,
  with approximately30.01s actual times for all three30s controls.
- CPU regression269passed/9explicit-CUDA-skipped; rerun10scoped checks after
  the allocator revision and25final-source search/lifecycle checks, including
  real old/new cleanup paths and a deliberately stopped controller.
- Preserve old artifacts and user design changes; no old live processes remained
  at the authorized stop check. Publish source/config/tests separately from outputs.

## 2026-10-19 — 0.4.5 public-state teacher bottleneck diagnosis

- Isolate V1.2.3 from the running V1.2.2 and production: freeze64 public states
  from32 registered development environments, two producers, stage/action strata.
- Screen every legal root under original/space/habitat continuations; freeze
  discoveries before independent common-sample confirmation of the same root set.
  Preserve negative results, components, action types, traces and incomplete attempts.
- Add explicit stack/anchor/resource feasibility and compatible shared-terrain
  goals as diagnostic heuristics; retain true terminal score and original control.
- Cluster uncertainty by source environment, require complete fixed prefixes, and
  distinguish continuation gains from root-preference interactions.
- Queue behind the existing CPU lock; freeze source/bank/plan and use single-thread
  workers, independent deadlines, receipts and automatic reports. No new RL run,
  old-task interruption or deployment promotion.
- Verify256 distinct CPU cases across full regression and admission-safe lifecycle
  reruns;9 explicit-CUDA checks remain unexecuted. Final-source train calibration
  completes2/2 states with1296 terminal samples. Fix unreachable-card slot filling
  and label training calibration separately from development diagnostics.

## 2026-10-19 — 0.4.4 public terminal-rollout teacher and compute diagnosis

- Preserve the historical width6/rollouts4/depth2turn/cap384 short-search algorithm;
  scale actual sample counts and proportional caps at1/4/16/64x. Add a separate
  heuristic-to-natural-terminal teacher with public conditional future sampling,
  common candidate samples and an exact public-action cache, not learned dynamics.
- Freeze development panels and three search seeds; report components, actual
  solver/CPU/wall costs, root coverage, horizon/terminal fractions and every failed
  or censored attempt. Average search repetitions before environment-level pairing;
  only fully covered predeclared panels enter the main curve.
- Add frozen-source, single-thread CPU workers, a half-physical-core resource guard,
  process-level timeouts, independent absolute-deadline watchdog, durable heartbeats,
  and automatically refreshed JSON/CSV/SVG/Chinese reports with preflight accounting.
- Test public-information equivalence, legal terminal trajectories, sample-budget
  consumption, cache/restore equivalence, non-pseudoreplicated aggregation, real
  worker timeout/global deadline, and cleanup after a deliberately stopped controller.
- Final b35 CPU regression:238passed,9explicit-CUDA checks skipped; all three
  actual timeout/cleanup lifecycle checks pass. Training-seed calibration completes8/8
  games; retain both the1x gains and4x regressions without development-based tuning.
- Keep old PPO artifacts, test boundaries and production policy pointers unchanged.
  Calibration uses training seeds only; no policy-quality or optimality claim.

## 2026-10-04 — 0.4.3 mature-policy numerical repair and audited recovery

- First publish the pre-fix snapshot32d0c66, then reproduce the saved E11_T16_913
  failure on its original b35GPU5: deterministic FP32 batch-shape forward drift,
  1.763686e-4 at the unchanged1e-4 pre-update gate; identical-shape repeats agree.
- Add explicit *_T16_F64 variants for all four matched models. Keep old variants,
  initialization values, public inputs, full-game collector, objective and PPO
  hyperparameters intact; use FP64 forward/gradients/Adam, not a relaxed check.
- Add new-root numeric continuation with exact parent source/config/hash checks,
  preserved parameters/Adam/RNG/counters, complete-boundary progress-only recovery
  selection, inherited costs and explicit lineage. Ordinary resume remains strict.
- Verify226 CPU regression tests, plus9 actual CUDA tests including the retained
  failing-before/passing-after witness. All12 mature checkpoints pass76 rollout
  batches/777 optimizer updates with maximum probability ratio error4.09e-14.
- Preserve old sources/results/failure witnesses and deployment; resume four-card
  research independently after gates. Diagnostics are not formal curve points;
  no confirmation/final-test selection or policy-quality improvement claim.

## 2026-10-04 — V1.2.1 / 0.4.2 research snapshot before numerical repair

- Publish isolated E00/E01/E10/E11 factorial implementations, fresh disjoint splits,
  immutable research registry, source-bound checkpoints and guarded final-test entry.
- Add separately identified T16 batched collectors, shared-memory CPU environments,
  unchanged full-game PPO/STOP semantics, continuous GPU scheduling and pipelined
  immutable-checkpoint development evaluation with backlog backpressure.
- Include semantic, update, resume, subprocess and CUDA opt-in tests; measured b35
  end-to-end speedup3.42–3.72x with seven workers under eight-core allocations.
- Record all12runs reaching10M actions; E00_T16 development128 three-seed mean81.33
  versus frozenINC72.87. No confirmation/final-test or production promotion claim.
- Explicitly retain known late-training probability-consistency failure at batch12409,
  stopped-state provenance and the original1e-4 gate. Repair is not part of this snapshot.
- Pre-publication full regression:215passed,4opt-inCUDA checks skipped in the ordinary
  CPU suite; the separately reserved CUDA continuation checks passed in prior verification.
- Publish source/tests/research docs only; preserve generated weights, logs, failed
  witnesses and archived source locally, outside Git.

## 2026-10-04 — Source-preserving parallel V1.2 scheduling

- Add an independently hashed orchestration driver for concurrent method/seed jobs
  on idle b35 GPUs, with one job per card and the original shared eight-core affinity.
- Hand off only after the active child writes complete output; verify process identity,
  restore old scheduling on failed pre-handoff checks, and preserve/reuse completed work.
- Keep training source/checkpoints/hyperparameters intact. Serialize timed evaluation
  outside GPU training stages; retain original selection and publication gates.
- Sum per-device job reservations, include prior costs, and enforce both original
  14,400 GPU-second ceiling and original absolute deadline with an independent watchdog.
- Test actual concurrent CPU training subprocesses, checksum/config-checked reuse,
  evaluation exclusion, graceful handoff/fallback, PID reuse and overlapping GPU accounting.
- Isolate device-specific instability via identical captured inputs on five GPUs;
  exclude GPU1, retain strict probability checks, and verify real BC-to-PPO updates
  on GPUs4/5. Automatically reuse a stopped prior run without signaling unrelated PIDs.

## 2026-10-04 — V1.2 animal RL reliability and continuation

- Reproduce a real CUDA PPO log-prob failure; use float64 probability arithmetic
  without changing float32 networks or relaxing the 1e-4 consistency gate. Capture
  failing batches and keep a KL early-stop guard on optimizer updates.
- Add real on-policy finite-horizon animal diagnostics, exact value gaps, legal
  teacher-prefix replay, source-game/layout holdouts and explicit missing coverage.
- Add hash/source/split/seed-checked BC-to-PPO weight initialization with fresh Adam
  and rollouts; retain strict exact-resume behavior and inherited training lineage.
- Wire shared-network pure PPO, frozen BC and BC-to-PPO comparisons with independent
  controls, true-score/animal gates, explicit RL contribution and nominated-artifact checks.
- Continue the original allocation with all prior charges and its original absolute
  deadline. Preserve failed runs and deployed strategies until verified improvement.
- Verify 171 regression tests, including real BC-to-PPO CLI initialization, fresh
  rollouts, exact resume, held-out rejection and positive/negative promotion gates.
- No trained-policy performance improvement is claimed by this code release.

## 2026-10-04 — V1.2 bounded learning pilot and timed deployment

- Add versioned 4564/884/240 Harmonies heads with uniform STOP, slot/card public
  observations, strict metadata and exact optimizer/RNG training continuation.
- Add parent-owned timed_score_v1 settlement, killable policy lifecycle and framed
  deadline-aware IPC. Aggregate every attempt, preserve partial scores and timing tails.
- Add search demonstrations, no-chance endgame diagnostics, staged three-seed
  PPO/BC and fixed holdouts; distinguish warm-start and actual-wall-time objectives.
- Add source-frozen one-GPU/eight-core four-hour watchdog and full cost ledger;
  validation-only automatic promotion, verified legacy imports and rollback pointers.
- Add human UI countdown/STOP/expired-save handling and new-game policy refresh.
  Preserve all V1.1 artifacts; human setting-matched target remains unavailable.
- Publish code/plan/runbook, not an unmeasured performance improvement. Generated
  run status, weights, logs and scores remain in versioned outputs/v12 directories.

## 2026-10-03 — V1.1 review fixes and stronger baselines

- Reject cross-run train/holdout contamination before candidate evaluation; retain
  run-qualified identities and full provenance. Load each candidate's actual
  hidden width, network and encoding metadata rather than assuming 128.
- Add action-feature PPO and explicitly supervised heuristic imitation for Micro
  and TIE; retain Harmonies flat PPO. Add fixed-set diagnostic and three-seed plans.
- Add turn-aware, hard-budget search and animal-potential leaf evaluation, public
  information safeguards, component metrics and deterministic Runner seed shards.
- Verify 132 tests, 4992 completed frozen test games, 39 policy hashes and 15
  trained-policy isolated restores. Preserve V1 source-bound models and archive.
- Add real animal placement/completion/save browser scenario. Full three-game
  browser regression passed after compacting display-only policy labels; preserve
  the initial overflow screenshots and all substantive model metadata.
- Publish package 0.3.0 source and reproducible launch/report/audit/package scripts;
  generated training models, raw logs and screenshots remain in the local bundle.

## 2026-10-03 — ZIP restore regression

- Independent restoration from the first V1 ZIP exposed missing empty workspace
  directories. Preserve required empty directories explicitly in the ZIP manifest
  and entries, and add a real export/extract/Runner-restore regression test.
- Keep the failed candidate archive for diagnosis; the final archive uses a new
  filename. No game, policy weights, frozen evaluation or runtime source changed.
- Final full suite after the two packaging regressions: 107 passed.

## 2026-10-03 — V1 initial repository delivery

- Preserve V0.1 and add Micro Tiles, Take It Easy!, Harmonies solo A engines,
  public-information search, finite masked RL encodings and exact game saves.
- Add random/heuristic/bounded-search/PPO, real GPU training, validation-only
  selection, portable policy manifests and frozen common-Runner evaluation.
- Add three-game human/watch/hint/takeover/challenge UI and explicit-task replay.
- Verify 105 tests, actual browser interactions, three moved-policy restores,
  and 1920 completed frozen test games with no illegal actions or failures.
- Source is published separately from generated runs/weights; local review bundle
  includes trained/untrained artifacts, provenance, reports and raw evaluation logs.
