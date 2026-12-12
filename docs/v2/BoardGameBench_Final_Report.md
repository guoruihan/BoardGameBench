# BoardGameBench

> Earlier text draft. The illustrated six-page report is maintained in the [LaTeX source](BoardGameBench_Final_Report.tex), with its [figures](final_report_figures/).

## Evaluating LLM agents as strategy developers

**Bangji Yang, Chumeng Liang, Evie Zhang, and Ruihan Guo**\
Course Final Report · December 14, 2026

### Abstract

We built BoardGameBench to test whether a language-model agent can develop an autonomous program from rules and limited practice across 16 two-player board games. Nine agent configurations produced 144 frozen submissions, which we evaluated in 13,824 hidden matches against three calibrated opponent tiers. With zero model calls during play, 3,381 of 3,456 matches finished naturally. Performance varied by game: 28 of 36 pairs of agents reversed their ordering across titles. In Clever, one agent checked its simulator against referee replays and its submission earned all 24 available zero-call win points. Raising the optional consultation cap from zero to four did not improve aggregate scores. Only 4.8% of positive-cap matches received a reply, and some replies simply repeated the program's preferred action.

### 1. Motivation

Board games make strategy development measurable. A program must turn rules into decisions, manage actions whose effects unfold across turns, and continue to work as the state changes. For example, a die choice in Clever can change the dice available later and trigger a chain of bonus actions.

AAArena [1] likewise evaluates coding agents that develop executable strategies through game feedback. BoardGameBench studies how agents build and verify strategies for original board games and evaluates the same frozen program with and without access to optional in-game model advice.

### 2. Benchmark and evaluation

**Develop.** Each agent received the original rules, observation and action schemas, examples, and a sample trajectory visible to one seat. It had 45 minutes, four physical CPU cores, 16 GiB of memory, and up to four practice matches against the strong fixed opponent. Agents could write their own heuristics, search, or simulators. The referee exposed seat-specific observations and legal actions. Opponent hands and future draws stayed hidden wherever the game rules required it. Opponent implementations and private referee state stayed on the evaluator side [2].

**Freeze and evaluate.** For each model–game assignment, we froze one submission and reused it at per-game consultation caps *K* = 0, 1, 2, and 4. A call was optional. At each cap, the submission played eight hidden matches per opponent tier, four in each seat. Test starts were separate from practice starts and independently sampled across caps. The schedule was **9 models × 16 games × 3 tiers × 4 caps × 8 matches = 13,824 matches**. A natural win earned 1 point, a draw 0.5, and a loss 0. Unfinished games contributed zero to points per scheduled game and were counted separately. This gives each game equal weight without combining incompatible raw scores.

<!-- pagebreak -->

### 2. Benchmark and evaluation (continued)

**Calibrate the opponents.** The V3 roster uses game-specific heuristics and bounded search, with depth, time, and evaluation terms adjusted by game. In Harmonies, the strong and middle tiers use the same evaluator with different search budgets. The weak tier uses the middle tier's budget with the future terrain and animal terms disabled. We checked strong versus middle, middle versus weak, and strong versus weak on held-out starts with swapped seats. All 48 comparisons passed the calibration criteria, including at least 60% win points for the higher tier, a 95% interval lower bound above 50%, and at least 95% natural completion. Of 4,604 confirmation games, 4,603 finished naturally. These tiers establish an ordering within each game [3].

### 3. How well do the programs play independently?

At *K* = 0, the frozen submissions earned **1,194 of 3,456 possible win points (34.55%)**, and **3,381 matches (97.83%)** finished naturally. The aggregate rate declined from **47.70%** against weak opponents to **33.38%** against middle and **22.57%** against strong opponents. Across all four caps, **13,514 of 13,824 matches (97.76%)** finished naturally. At *K* = 0 alone, 25 submissions completed all 24 games and earned zero points. Control of the game interface and competitive play therefore merit separate measurements [4].

| Agent configuration | Win points / 384 | Point rate | Natural finishes / 384 |
| --- | ---: | ---: | ---: |
| GPT-6.2 Sol | 244.5 | 63.67% | 364 |
| GPT-6 Astra | 227 | 59.11% | 382 |
| Claude Opus 5.5 | 202 | 52.60% | 360 |
| Claude Opus 5 | 162 | 42.19% | 383 |
| GPT-6 Sol | 123 | 32.03% | 383 |
| GPT-5.6 Sol | 106 | 27.60% | 381 |
| Claude Sonnet 5.5 | 67.5 | 17.58% | 384 |
| Claude Haiku 5.5 | 33 | 8.59% | 384 |
| GPT-6 Luna | 29 | 7.55% | 360 |

*Table 1. Zero-call outcomes. Each configuration played 384 scheduled matches across the same 16 titles and three opponent tiers.*

**Relative strengths depend on the game.** For 28 of the 36 agent pairs, each agent outscored the other in at least one title. For example, GPT-6.2 Sol scored 72.2% versus GPT-6 Astra's 55.6% across the three engine-building games. Astra led 65.3% to 44.4% across the three worker-placement games. The comparison includes execution failures and variation across sampled starts. These results describe the submitted programs against this opponent roster [4].

**Game roster.** Calico, Cascadia, Century: A New World, Century: Spice Road, Clever, Dominion, El Dorado, Gizmos, Harmonies, Jaipur, Machi Koro, Patchwork, Splendor, Stone Age, Targi, and Toy Battle.

<!-- pagebreak -->

### 4. What did the agents build and verify?

**Clever · modeling stochastic transitions.** GPT-6 Sol simulated one move and estimated the value of the resulting score sheet, earning 20/24 zero-call points. GPT-6.2 Sol implemented a C++ simulator and reused samples of future rolls across candidate actions to compare downstream bonuses. A referee replay showed that filling an orange-track cell with a white die could trigger an extra-action window that its simulator had omitted. After fixing the transition, the agent matched 72 legal-action sets and 198 public-state transitions, excluding fresh dice outcomes from the transition check. The frozen program earned 24/24 points. Median program CPU time per game was 0.29 seconds for the one-step program and 2.29 seconds for the sampling program. This comparison describes two complete submissions and does not isolate the contribution of search depth [4, 5].

**Cascadia · comparing candidate strategies.** GPT-6 Astra tested whether rewarding placement opportunities for future elk and salmon improved its evaluator. It compared both versions on the same 40 simulated starts. The new evaluator earned more elk and salmon points, while its mean total score fell. The agent kept the original evaluator, and the frozen submission earned 19/24 zero-call points. The matched comparison explains the choice made during development [5].

**Development budget · actual opportunities varied.** The development attempts that contributed the final submissions lasted a median of 9.84 minutes. Agents started 365 practice matches, and 52 of 144 submissions used all four slots. GPT-6 Astra used four practice matches in about 12 minutes on Century: Spice Road, including a final run from a clean directory. Claude Opus 5 spent its 45 minutes on work that included local simulation and self-play, with no referee practice games. The two programs earned 24/24 and 7/24 zero-call points, respectively. The strategies, feedback sources, and starts differed. Gateway interruptions also reduced effective development time in some assignments [4, 5].

**Deployment · validate the actual submission.** Three submissions accounted for all 233 execution errors: a Calico observation type mismatch (96 games), a missing imported module in Toy Battle (96), and a missing field in a Stone Age scoring branch (41). Another 73 games reached a step cap, with traces showing repeated moves or resource trades in El Dorado and Targi. The other four unfinished matches ended at a CPU cap or a referee rule boundary. A scoring check alone did not guarantee faithful delivery: in Harmonies, an Opus 5 development log reported scoring agreement on 74 boards, but the frozen package omitted its tuned parameters and used defaults [4, 5].

**Dominion · verify legal actions with terminal consequences.** Of 270 losses across all consultation caps, 62 ended when the submitted program bought the last Province and immediately lost under the game's scoring rules. One program won all three of its practice games yet made this mistake nine times in hidden play. Another explicitly tested a tied-score case with unequal turn counts and had zero such losses. Referee traces identify the action that ended the game, while the outcome after choosing another move remains unknown [4, 5].

<!-- pagebreak -->

### 5. What did in-game consultation add?

The formal experiment varied the maximum number of calls per game. Aggregate win points per scheduled match were **34.55%, 33.85%, 33.77%, and 33.56%** at caps of 0, 1, 2, and 4. The independent starts and optional use of advice limit interpretation: these are observed results for four deployment settings, and they do not estimate the effect of advice at the same game state [6].

| Call cap | Natural finishes | Win points | Metered requests | Successful replies | Matches receiving text |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3,381 | 1,194 | 0 | 0 | 0 |
| 1 | 3,382 | 1,170 | 368 | 148 | 148 |
| 2 | 3,377 | 1,167 | 665 | 280 | 176 |
| 4 | 3,374 | 1,160 | 1,025 | 422 | 177 |

*Table 2. Formal consultation experiment. Each row has 3,456 scheduled matches. A match may receive multiple successful replies.*

**Most matches never received advice.** Only 16 of 144 submissions attempted a consultation, and nine received at least one successful text response. Of 10,368 positive-cap matches, 1,144 attempted a request, 1,095 had a metered request, and **501 (4.8%)** received at least one text response. Raising *K* from 2 to 4 added 360 metered requests and increased coverage by one match in aggregate.

**Some requests exhausted their budgets before producing text.** Of 2,058 metered requests, 1,205 ended in output truncation. In 518 GPT-5.6 Sol requests, reasoning consumed all 32 allocated output tokens. Such truncation can prevent delivery even when the tool asks for only an action index [6].

**Delivered advice can repeat or change a local choice.** In Gizmos and Toy Battle, all 148 successful GPT-5.6 Sol replies selected the action the program had already ranked first. Both prompts exposed local scores, so the audit cannot distinguish agreement with the evaluator from sensitivity to the scores or candidate order. In Century: A New World, a Claude Opus 5.5 program consulted when the top two local scores were close. Of 164 successful replies, 24 changed the action confirmed by the referee. In one case the reply caused the program to upgrade a resource before resting. With no alternate trajectory from the same state, the game outcome cannot establish a benefit from that decision [6].

<!-- pagebreak -->

### 5. What did in-game consultation add? (continued)

**A separate paired Harmonies pilot tested strategic goals.** GPT-6.2 Sol provided goals that a fixed local planner could carry across turns. We played the same three starts in both seats at each cap against a frozen copy of the zero-call planner. All 42 replies were accepted. Each positive-cap trajectory first diverged from its zero-call counterpart through a changed legal action by the advised program. The four conditions earned **3/6, 5/6, 5/6, and 0/6** points. Mean active wall time increased from 76.6 seconds at zero calls to 154.7 seconds at four calls. The pilot shows that advice changed behavior and that higher call frequency did not produce a monotonic gain in these starts. Three independent seeds are too few to establish a reliable gain or harm [7].

### 6. Limitations and conclusion

**What the benchmark measures.** The comparison includes the model, its native development runner, and the inference route. One adopted submission per model and game gives limited evidence about repeatability, and development interruptions affected usable time. The opponent tiers are calibrated within each title, so their score gaps are specific to the roster. These matches give no comparison to a full, matched direct model-play baseline, so we cannot quantify a speedup or cost advantage over asking the model to play every turn.

**What we learned.** Agents delivered programs that usually finished games independently, and the strongest submissions exploited different game mechanisms. Replay-based checks could expose small rule errors with large downstream effects. Clean-package checks and targeted endgame tests addressed failures that ordinary practice missed. In-game advice rarely reached programs in the full panel, and audited replies often preserved the local decision. A follow-up could pair hidden seeds and seats and compare the same local policy with real, withheld, and shuffled advice. Repeating development independently would also help separate reproducible strategy-development behavior from the outcome of one session.

### References and project evidence

[1] K. Yang et al. [*Can AI Agents Learn Their Way to the Top? Evaluating Heuristic Learning in a Long-Running Game Agent Competition*](https://arxiv.org/abs/2610.12341). arXiv:2610.12341, 2026.

[2] BoardGameBench. [Course evaluation protocol](https://github.com/guoruihan/BoardGameBench/blob/6aeaaf9/docs/v2/Course_Base_Game_Agent_Evaluation_zh.md), 2026.

[3] BoardGameBench. [V3 opponent construction and calibration](https://github.com/guoruihan/BoardGameBench/blob/6aeaaf9/docs/v2/Course_Agent_Baselines_zh.md), 2026.

[4] BoardGameBench. [Formal cohort and research findings](https://github.com/guoruihan/BoardGameBench/blob/6aeaaf9/docs/v2/pilot/Course_Agent_Research_Findings_zh.md), 2026. Final workbook: *BoardGameBench_Course_Results_9x16_Final.xlsx*.

[5] BoardGameBench. [Development capability analysis](https://github.com/guoruihan/BoardGameBench/blob/6aeaaf9/docs/v2/pilot/Course_Agent_Capability_Analysis_zh.md) and [development budget and failures](https://github.com/guoruihan/BoardGameBench/blob/6aeaaf9/docs/v2/pilot/Course_Agent_Development_Budget_and_Failures_zh.md), 2026.

[6] BoardGameBench. [Online consultation and action audit](https://github.com/guoruihan/BoardGameBench/blob/6aeaaf9/docs/v2/pilot/Course_Agent_Inference_Time_Analysis_zh.md), 2026.

[7] BoardGameBench. [Paired Harmonies consultation pilot](https://github.com/guoruihan/BoardGameBench/blob/6aeaaf9/docs/v2/pilot/GPT62_Macro_Dose_20261130_zh.md), 2026.
