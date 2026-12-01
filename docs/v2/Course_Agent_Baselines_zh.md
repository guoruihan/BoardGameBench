# BoardGameBench 课程版基线说明

9×16 课程评测使用 **V2.1.0 的 V3 固定对手清单**。每款原版游戏有弱、中、强三档程序，由评测器运行，局内零语言模型调用。参测 Agent 在开发期自己写策略，只能通过席位观察、合法动作及对局反馈与固定对手交互。对手源码、评分及隐藏游戏状态留在评测侧。 [课程评测协议](Course_Base_Game_Agent_Evaluation_zh.md)

## 对手策略是怎么做的

1. **用公开信息做手写估值和有限规划。** 通用 PublicPlanner 对合法动作打分，保留高分及不同类型的候选。从与当前观察相容的随机世界重采样，同轮候选共用样本，再短步推演。真正到终局时取官方胜负，其余局面用游戏专属估值。通用默认上限为每次 0.14 CPU 秒、每局累计 24 CPU 秒、六个候选和三轮抽样。各专项实现有各自的限制。 [通用白盒规划](pilot/Family_Public_Planner_Baselines_zh.md) · [实现](../../src/boardbench/families/public_planner.py)
2. **针对游戏里的具体瓶颈强化。** Calico 联合看当前摆放、市场选牌和下一步落点。Dominion 限制中期过量买银币，按公共牌堆余量调整转分阈值。Machi Koro 对每个合法建设动作估计双方建齐地标还要几回合，比较地标顺序、金币和掷骰收入。El Dorado 强档按回合规划手牌的移动用途。两款 Century、Clever、Targi 和 Harmonies 的 V3 三档沿用已确认方案。 [十款专项升级](pilot/White_Box_Gap_Followup_zh.md) · [Machi Koro 地标竞速](pilot/Machi_Koro_Race_Planner_zh.md)
3. **生成不同复杂度的档位候选。** 中档常用上一代强档或通用规划器。弱档可按手写评分贪心走、从高排名动作按固定权重采样、或缩短搜索。Dominion 弱档按 92:6:2 抽取公开估值前 3 名。Gizmos 和 Splendor 弱档用每次 0.06 CPU 秒、最多三个候选的浅规划。Harmonies 强档是冻结 C++ P0，单次上限 18 秒，中档用同一程序限至 0.08 秒，弱档用相同预算，将未来地形和动物潜力的估值设为零。 [分档实测](pilot/White_Box_Retier_zh.md) · [档位构造器](../../src/boardbench/families/white_box_tiers.py) · [Harmonies 运行器](../../src/boardbench/families/white_box_harmonies_tiers.py)

## 怎么确认三档

每款游戏检查 **强对中、中对弱、强对弱**，共 48 条直接对阵。先筛选候选，再在保留种子上复验。同一环境种子打两局并交换座位，以种子为配对单位。所有战果按官方终局判定，赢、平、负分别计 1、0.5、0 胜点。 [V3 分档报告](pilot/White_Box_Retier_zh.md)

每条边要求高档胜点比例至少 60%，逐边 95% 区间下界高于 50%，自然完赛率至少 95%，把未完赛计为高档负局时仍过半。区间取种子配对 bootstrap 与按独立种子数计算的 Wilson 区间的外包络。最终 **48/48 条边通过**，入表确认对局 **4,604 局，4,603 局自然完赛**。Jaipur 有一局触及官方规则未决分支，该种子的两局从配对估计中排除。档位刻画各游戏内的实测顺序，档距随游戏而变。例如 Splendor 强对中约 60.0%，接近验收线。 [逐边成绩和样本量](pilot/White_Box_Retier_zh.md) · [换座标定脚本](../../scripts/evaluate_white_box_tiers.py)

## 16 款游戏实际采用的策略

表中为实现标识。部分中档的策略标识是 strong，表示上一代强档方案。当前档位由所在列决定。 [V3 策略清单](../../configs/v2/white_box_difficulty_v3.json)

| 游戏 | 弱档 | 中档 | 强档 |
| --- | --- | --- | --- |
| Calico | `mild` | `strong` | `calico_sequence_v1` |
| Cascadia | `mild` | `strong` | `cascadia_reserve_v1` |
| Century: A New World | `rank` | `base` | `strong` |
| Century: Spice Road | `soft` | `base` | `strong` |
| Clever | `soft` | `base` | `strong` |
| Dominion | `dominion_rank92` | `strong` | `dominion_threshold_v1` |
| El Dorado | `el_dorado_greedy_v1` | `el_dorado_distance_v1` | `el_dorado_turn_v1` |
| Gizmos | `light` | `strong` | `gizmos_turns_v1` |
| Harmonies | `weak` | `middle` | `strong` |
| Jaipur | `rank` | `strong` | `jaipur_trade_v1` |
| Machi Koro | `near` | `strong` | `machi_race_v1` |
| Patchwork | `rank` | `strong` | `patchwork_market_v1` |
| Splendor | `light` | `strong` | `splendor_turns_v1` |
| Stone Age | `rank` | `strong` | `stone_growth_v1` |
| Targi | `rank` | `base` | `strong` |
| Toy Battle | `base` | `strong` | `toy_battle_families_v1` |

## 在课程评测中怎么调用

- **开发阶段**　每个模型和游戏有 45 分钟，最多开四局练习，对手固定为该游戏的 V3 强档。各练习采用独立开局，席位交替。
- **正式阶段**　同一冻结工具分别在三档对手及 K=0、1、2、4 下运行。每个难度与 K 的组合八局，两席各四局，每份工具共 96 局。正式种子域与开发分离，各 K 档开局独立抽样。K 只约束被测工具的在线咨询。
- **版本核对**　评测器每局调用 WhiteBoxDifficulty.make_policy，先核对游戏配置和规则版本，再按清单创建指定席位的策略。首批、扩批及补跑的 14 份计划都记录了同一份 V3 清单，SHA-256 为 82a482c439cae50d60575573c05765c1a93a2bb9cb63c39dd698d193f07f0e50。最终覆盖 144 份工具、1,728 个分档单元和 13,824 局。 [课程跑器](../../src/boardbench/families/course_run.py) · [可信裁判](../../src/boardbench/families/pilot_gt.py) · [九模型结果](pilot/Course_Agent_Model_Solutions_zh.md)

## 结果里涉及的其他基线

| 比较项 | 含义与用法 |
| --- | --- |
| **V3 弱、中、强** | 九个模型面对共同的固定对手。按游戏与档位比较自主胜点、完赛率和策略开销。 |
| **同一冻结工具的 K=0** | 在线咨询实验的内部基准。工具全程独立运行。正 K 档使用同一份工具，自行决定是否咨询。 |
| **直接让模型逐步走棋** | 衡量模型直接决策的独立条件。已有局部诊断，同一 9×16 课程协议下的完整配对基线尚未齐备。 |
| **历史随机、学习和搜索对照** | 为研发与对手筛选提供参照。V1.7.4 池记录了规则启发式、冻结学习锚点 legacy 和每局累计 30、180、900 秒的搜索。部分搜索用冻结学习策略推荐根动作或续玩。正式课程对手的身份由 V3 清单决定。 |

历史学习对照的 V1.6 PPO 按游戏独立训练。它用 24 维候选动作特征和两层 64 单元 Tanh 编码器，在冻结的启发式或 CEM 先验上学习动作分数残差。规则策略和公开模拟构成课程 V3 对手。旧学习权重保留在历史对照池中。 [V1.6 训练方法](../v160/Methods.md) · [V1.7.4 冻结对手池](../v174/Joint_Policy_Pool_zh.md) · [历史直接走棋诊断](pilot/Sol_Direct_Token_Diagnostic_zh.md)
