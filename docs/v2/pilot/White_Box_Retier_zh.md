# V2.1.0 双人任务白盒对手难度档

[评测侧 V3 清单](../../../configs/v2/white_box_difficulty_v3.json)固定最新一批最强白盒作为高档。和上一份清单相比，11 款游戏更新了中、低档，Century 两款、Clever、Harmonies、Targi 沿用已确认的三档。新的中档通常来自该游戏的上一代强档，低档保留按规则选招或短视规划的能力。Harmonies 的高档用原版 P0，中档用限至每次 0.08 秒的 P0，低档用相同预算、以当回合得分为主的 P0。

每条边均在官方双人规则下直接对局，同一种子交换两个座位。表中记录较高档的胜点和两座位均自然终局的局数，平局记半点。方括号为逐边 95% 区间，按独立种子计算，取配对 bootstrap 和 Wilson 区间的外包络。逐边要求胜点率至少 60%、区间下界高于 50%、自然终局率至少 95%，并把未完成局计作较高档负局时仍过半。档位表示各自游戏内的经验顺序。

## 直接对抗

48 条边均达到门槛。入表的确认对局共 4,604 局，4,603 局自然终局。Jaipur 高对中有一局触及官方规则的未决分支，该种子的两局均从配对估计中排除。

| 游戏 | 高档策略 | 中档策略 | 低档策略 | 高对中 | 中对低 | 高对低 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `calico` | `calico_sequence_v1` | `strong` | `mild` | 80/128 [50.3%–73.3%] | 40/56 [52.9%–84.7%] | 67/80 [69.5%–92.1%] |
| `cascadia` | `cascadia_reserve_v1` | `strong` | `mild` | 104/128 [70.0%–88.9%] | 50/56 [72.8%–96.4%] | 77.5/80 [86.2%–100.0%] |
| `century_a_new_world` | `strong` | `base` | `rank` | 40/56 [52.9%–84.7%] | 52/56 [77.4%–98.2%] | 51/56 [75.0%–98.2%] |
| `century_spice_road` | `strong` | `base` | `soft` | 49/56 [70.6%–96.4%] | 42/56 [56.6%–87.3%] | 54/56 [82.3%–100.0%] |
| `clever` | `strong` | `base` | `soft` | 43/56 [58.5%–89.3%] | 50/56 [72.8%–96.4%] | 50/56 [72.8%–96.4%] |
| `dominion` | `dominion_threshold_v1` | `strong` | `dominion_rank92` | 83.5/128 [53.0%–75.7%] | 76.5/96 [66.3%–88.7%] | 82.5/96 [73.4%–93.1%] |
| `el_dorado` | `el_dorado_turn_v1` | `el_dorado_distance_v1` | `el_dorado_greedy_v1` | 84/96 [75.3%–94.1%] | 74/96 [63.5%–86.7%] | 82/96 [72.8%–92.8%] |
| `gizmos` | `gizmos_turns_v1` | `strong` | `light` | 90/128 [58.2%–80.1%] | 45/56 [62.4%–91.0%] | 68/80 [70.9%–92.9%] |
| `harmonies` | `strong` | `middle` | `weak` | 35/40 [66.9%–96.0%] | 53/60 [72.3%–95.6%] | 27/28 [73.2%–100.0%] |
| `jaipur` | `jaipur_trade_v1` | `strong` | `rank` | 81/126 [51.9%–75.0%] | 47/56 [66.4%–93.2%] | 66/80 [68.1%–91.3%] |
| `machi_koro` | `machi_race_v1` | `strong` | `near` | 253/320 [72.1%–84.6%] | 78/112 [56.7%–80.1%] | 274/320 [79.4%–90.2%] |
| `patchwork` | `patchwork_market_v1` | `strong` | `rank` | 104/128 [70.0%–88.9%] | 68/80 [70.9%–92.9%] | 68/80 [70.9%–92.9%] |
| `splendor` | `splendor_turns_v1` | `strong` | `light` | 134.5/224 [50.8%–68.6%] | 70/96 [59.0%–83.4%] | 72/96 [61.2%–85.1%] |
| `stone_age` | `stone_growth_v1` | `strong` | `rank` | 138/224 [52.4%–70.1%] | 42/56 [56.6%–87.3%] | 68/80 [70.9%–92.9%] |
| `targi` | `strong` | `base` | `rank` | 40.5/56 [53.9%–85.4%] | 53/56 [79.8%–100.0%] | 52.5/56 [78.5%–99.1%] |
| `toy_battle` | `toy_battle_families_v1` | `strong` | `base` | 117/188 [52.1%–71.4%] | 40/56 [52.9%–84.7%] | 55/80 [53.3%–80.9%] |

Splendor、Stone Age、Toy Battle 的高对中各合并两批种子互不重复的确认对局。最近一批各自为 71/128、74/128、75/128。Splendor 合并后的胜点率 60.04%，Calico 高对中的区间下界 50.3%，这两个档差接近验收线。此前确认的来源见[原始难度标定](../White_Box_Difficulty_Tiers_zh.md)、[Machi Koro 复验](Machi_Koro_Race_Planner_zh.md)和[十款专项升级](White_Box_Gap_Followup_zh.md)。Harmonies 的区间按本页的统一估计方法从原始对局重算。

## 新补跑的分档

- **Dominion** 的低档对专属公开估值排序后的前三个动作按 92:6:2 采样。中对低的胜点率从默认分法的 96.4% 收窄到 79.7%。低档每侧每局约 0.04–0.05 CPU 秒。
- **Splendor** 的低档用每步最多 0.06 CPU 秒的浅规划。中对低从 93.8% 收窄到 72.9%。低档每侧每局约 0.70–0.72 CPU 秒。
- **El Dorado** 的中档用单分支路线规划，提高对落后探险者的权重。低档按冻结的手写估值贪心选招。原强档作为中档约需每侧每局 14.36 CPU 秒，入选中档用 0.23–0.27 秒，低档约 0.10–0.12 秒。

新补跑且入表的 7 条边各包含 48 个成对种子，共 672 局，全部自然终局。复验汇总在本地 `outputs/v2/white_box_retier/`。Dominion 的两条边见 `dominion/confirm/`，Splendor 的两条边见 `splendor/light_confirm/`，El Dorado 的高对中见 `el_dorado/confirm/`，两条低档边见 `el_dorado/confirm_fast_low/`。El Dorado 的实验标识 `beam_distance` 与 `pool:heuristic` 对应清单里的 `el_dorado_distance_v1` 与 `el_dorado_greedy_v1`。每目录保留赛程清单、逐局日志和统计汇总。

## 在评测器中选择档位

使用 [`WhiteBoxDifficulty`](../../../src/boardbench/families/white_box_tiers.py) 加载 V3 清单，每局每侧调用一次 `make_policy(game, tier, seat, seed)`。高、中、低分别传入 `strong`、`middle`、`weak`。Harmonies 另需[两套冻结本地产物](../White_Box_Difficulty_Tiers_zh.md#策略与运行入口)。清单用于评测器配置，参赛 Agent 通过正常对局与对手交互。正式 Agent 评测使用独立隐藏种子。
