# 16 个双人任务的白盒难度档

当前评测使用[重新标定的 V3 三档清单与结果](pilot/White_Box_Retier_zh.md)。

强档固定为 `v2.0.0` 的原版白盒，每款游戏单独标定。棋力对比使用官方规则和胜点，三档须同时通过强对中、中对低、强对低三条直接对阵。策略由评测器运行，参赛 Agent 通过正常对局与其交互。[V2 评测契约](Agent_Designed_Strategic_Interface_zh.md)

Machi Koro 的新版强档和独立验证见 [Machi Koro 地标竞速白盒](pilot/Machi_Koro_Race_Planner_zh.md)。此页记录原版三档的校准结果。

其余十款专项升级和新版清单的验证见[白盒专项升级与旧学习策略对照](pilot/White_Box_Gap_Followup_zh.md)。

## 如何选档

1. 用同一环境种子交换两个座位。前两轮分别验证原版强档、旧池锚点、上一版白盒、短视搜索和基于各游戏估值的排序选择。纯缩减搜索预算会在部分游戏产生几乎等强的策略，所以第二轮同时调整排序候选的采样强度。
2. 首次确认前为每款游戏固定三条边，用与筛选不相交的 28 个种子复验。后续只对区分度不足或相邻差距过大的任务调整方案，重新冻结候选并用全新的 40 或 56 个种子。正式 Agent 的隐藏种子另行保留。
3. 单条边要求换座均完成的种子上，高档胜点比例至少 60%，按种子配对的 95% 区间下界高于 50%，自然终局率至少 95%，且把所有未完赛计为高档负局时高档仍过 50%。区间取种子配对 bootstrap 和按独立种子数计算的 Wilson 区间的外包络，是逐边描述性区间。平局记半个胜点。实验日志保留无法完成的原因和上下界。

强中低档是每款游戏内的相对顺序。同一名称和预算在不同游戏之间没有统一的棋力尺度。首轮对历史 `legacy` 的小样本里，Calico、Cascadia、Dominion、Machi Koro 的旧策略取得更多胜点，说明固定强档提供的是本次难度梯的已知上端。历史对局和对手仍见 V1.7.4 的冻结清单。

## 结果

**16 个游戏全部通过三档验收。** 全部筛选和复验合计 **7,844 局**，全部自然终局。入选的三个直接对比都来自各自尚未用于选档的新种子。方括号为按独立种子计算的逐边 95% 区间。

| 游戏 | 中档 | 低档 | 强胜中 | 中胜低 | 强胜低 |
| --- | --- | --- | ---: | ---: | ---: |
| `calico` | mild | soft | 40/56 [53%–85%] | 40/56 [53%–85%] | 52/56 [77%–98%] |
| `cascadia` | mild | soft | 50/56 [73%–96%] | 41/56 [55%–86%] | 54/56 [82%–100%] |
| `century_a_new_world` | base | rank | 40/56 [53%–85%] | 52/56 [77%–98%] | 51/56 [75%–98%] |
| `century_spice_road` | base | soft | 49/56 [71%–96%] | 42/56 [57%–87%] | 54/56 [82%–100%] |
| `clever` | base | soft | 43/56 [59%–89%] | 50/56 [73%–96%] | 50/56 [73%–96%] |
| `dominion` | mild | soft | 54/56 [82%–100%] | 55/56 [85%–100%] | 56/56 [88%–100%] |
| `el_dorado` | light | mild | 57/80 [56%–83%] | 69/80 [72%–94%] | 77/80 [85%–100%] |
| `gizmos` | light | soft | 45/56 [62%–91%] | 45/56 [62%–91%] | 54/56 [82%–100%] |
| `harmonies` | P0 0.08 秒 | 当回合得分版 | 35/40 [67%–98%] | 53/60 [72%–96%] | 27/28 [73%–100%] |
| `jaipur` | rank | soft | 47/56 [66%–93%] | 44/56 [60%–90%] | 52/56 [77%–98%] |
| `machi_koro` | near | downshift | 78/112 [57%–80%] | 80/112 [59%–82%] | 97/112 [75%–93%] |
| `patchwork` | rank | wide | 68/80 [71%–93%] | 58/80 [57%–84%] | 71/80 [75%–95%] |
| `splendor` | rank | downshift | 75/80 [82%–99%] | 76/80 [83%–99%] | 80/80 [91%–100%] |
| `stone_age` | rank | soft | 42/56 [57%–87%] | 52/56 [77%–98%] | 52/56 [77%–98%] |
| `targi` | base | rank | 40.5/56 [54%–85%] | 53/56 [80%–100%] | 52.5/56 [79%–99%] |
| `toy_battle` | base | rank | 40/56 [53%–85%] | 45/56 [62%–91%] | 52/56 [77%–98%] |

- 首次确认中有四条边未过线。El Dorado 的中对贪心低档为 37/56，改用 86% 首选权重的低档后，中对低为 69/80。Patchwork 的中对低从 30/56 到 58/80，低档改用更宽的排序采样。Splendor 的浅搜索中档只被强档拿到 36/56，改用任务贪心排序后为 75/80。Machi Koro 的强对中首次为 38/56，全新种子复验为 78/112，区间下界从 49.3% 到 56.7%。
- Dominion 的浅搜索替代中档对强档区分度不足，保留两段间隔都较大的已验证方案。Harmonies 的上边实际 CPU 约 17.79 对 0.35 秒每侧每局，下边约 0.37 对 0.34 秒，较低两档的差距来自估值内容。

## 策略与运行入口

- `strong` 始终使用 V2.0.0 的原实现。`base` 使用首版 `PublicPlanner`，保留完整默认预算。`light` 每次规划最多 0.06 CPU 秒，只考虑 3 个候选，在 1 个公开信念抽样中看至多 3 步。
- `rank` 使用专属公开估值的最高排名动作。`mild`、`near`、`soft`、`downshift`、`wide` 从估值靠前的合法候选按冻结权重采样，不推进模拟世界。它们共享合法性过滤和公开防循环机制。策略随机性从对局种子和座位派生。档位与具体策略逐游戏锁定在[评测侧清单](../../configs/v2/white_box_difficulty_v1.json)。
- Harmonies 强档是原版 P0，预算为每次最多 18 秒、每侧外层 120 CPU 秒。中档用同一二进制，把单次规划最多限制为 0.08 秒。低档保持中档预算和完整回合规划，把未来地形和动物潜力估值设为零。与中档仅缩小搜索宽度的候选两次均为 6/12，未拉开差距。冻结依赖和校验见[可信侧运行模块](../../src/boardbench/families/white_box_harmonies_tiers.py)。

评测器每局每侧调用一次 `WhiteBoxDifficulty.make_policy(game, tier, seat, seed)`，返回的策略接收可信环境并给出当前席位动作。构造函数读取上述清单和官方规则配置。Harmonies 另传 `HarmoniesTierArtifacts(p0_root, weak_binary)`，加载哈希固定的产物。P0 产物在 `outputs/v2/p0_search_explore_20261129/`，低档二进制在 `outputs/v2/tier_calibration_20261201/harmonies/immediate`。用原始 P0 源和 GNU g++ 9.4.0 可按[准备脚本](../../scripts/prepare_harmonies_tier.py)重建低档，脚本校验输出哈希。

[换座标定脚本](../../scripts/evaluate_white_box_tiers.py)接受 JSON 赛程 `{game, a, b, pairs, seed_start}`，写入源码和对手池哈希、逐局成绩、自然终局和策略 CPU 数据。例如从已冻结的确认赛程复跑时使用新输出目录。

```sh
PYTHONPATH=src .venv-train/bin/python scripts/evaluate_white_box_tiers.py \
  outputs/v174/joint_pool_20261101/pool \
  outputs/v2/tier_calibration_20261201/confirm1.json \
  outputs/v2/tier_calibration_20261201/confirm1_replay --workers 32 --wall-limit 240
```

Harmonies 赛程使用 `strong`、`middle`、`weak`，并传入 `--harmonies-p0`、`--harmonies-weak` 的冻结产物路径。原始校准数据只存于本地 `outputs/v2/tier_calibration_20261201/`，每轮包含赛程、逐局 JSONL、汇总和源码标识。Harmonies 的单独运行记录在该目录的 `harmonies/` 下。其他游戏策略 CPU 包含构造和决策，Harmonies 的计时另含 C++ 子进程 CPU。限时搜索的完成轮数可能受主机和并发影响，复跑按种子配对汇总。
