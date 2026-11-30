# V2.1.0 白盒评测对手与 Agent 自主工具开发

V2.0.0 发布了以下 16 个白盒基线。后续以它们作为强档，为全部 16 个任务标定了[强、中、低三档对手](White_Box_Difficulty_Tiers_zh.md)。按[当前评测任务定义](Agent_Designed_Strategic_Interface_zh.md)，白盒由评测方充当黑盒对手，Agent 自行开发工具。保留 [`v1-final`](../V1_Closeout_zh.md) 和 [V1.7.4 联合对手池](../v174/Joint_Policy_Pool_zh.md)，供评测方标定历史 RL、搜索和启发式对手。V1.7.4 冻结池的清单 SHA256 为 `bff20b640b62f083d1902a03a29b4dbb2df3486d0b463c49f9d619aa5d5a5141`。

另有[课程版原版游戏 Agent 评测实现交接](Course_Base_Game_Agent_Evaluation_zh.md)：沿用相同基础描述和观察，只排除后续可能的环境变体；统一适应期，并比较同一冻结提交的 `K=0/1/2/4` 局内调用上限。评测流程目前是待实现协议。

## 当前白盒难度档

[16 个任务的 V3 对手清单](../../configs/v2/white_box_difficulty_v3.json)采用最新一批强档，按每款游戏的直接对局重新选择中、低档。评测器使用 `strong`、`middle`、`weak` 三个档位键。[逐游戏分档与换座结果](pilot/White_Box_Retier_zh.md) · [十款强档专项结果](pilot/White_Box_Gap_Followup_zh.md)

## V2.0.0 白盒基线

Machi Koro 的后续版本使用[地标竞速白盒](pilot/Machi_Koro_Race_Planner_zh.md)作为新版强档，可用专用分档配置加载。下表保留原始发布实现。

表中 15 个仓库内实现的策略源码以提交 `d98563b03bdeda001ebcce8d524e712b4e694ca4` 为准。调用入口均在 `boardbench.families` 下。首版 `PublicPlanner` 用默认配置，每局 24 CPU 秒、每次规划 0.14 CPU 秒，最多 6 个候选和 3 组抽样。专属实现使用各自的发布配置。

| 游戏 ID | 固定白盒基线 | 可信侧入口 |
| --- | --- | --- |
| `harmonies` | 原版自适应 P0 | 冻结 C++ `p0` 和公开观察适配器，见下文 |
| `century_a_new_world` | `new_world_routes_v1` | `play.make_policy`，`kind=specialized_planner` |
| `century_spice_road` | `spice_routes_v1` | `play.make_policy`，`kind=specialized_planner` |
| `clever` | `clever_combinations_v1` | `play.make_policy`，`kind=specialized_planner` |
| `stone_age` | 整轮派工和结算 | `planning_stone_rounds.StoneRoundDelivery` |
| `targi` | 整轮摆人与交点购买 | `planning_targi_rounds.TargiPlans` |
| `toy_battle` | 专属战术模拟 | `planning_toy_rollout.make_toy_battle_policy` |
| `calico`、`cascadia`、`dominion`、`el_dorado`、`gizmos`、`jaipur`、`machi_koro`、`patchwork`、`splendor` | 各任务首版专属估值和有界规划 | `public_planner.PublicPlanner` |

首版策略使用[配对评估脚本](../../scripts/evaluate_public_planners.py)。该脚本总是运行 `PublicPlanner`。复跑六个专属实现时，使用上表入口和对应报告示例。[首版策略与复跑](pilot/Family_Public_Planner_Baselines_zh.md) · [Century、Clever 和 Targi](pilot/Family_Deep_Planner_Campaign_zh.md) · [Stone Age 和 Toy Battle](pilot/Family_Continuous_Iteration_zh.md)

Harmonies P0 采用原版自适应预算，每次规划最多 18 秒、每局每侧外层上限 120 CPU 秒。冻结文件与本地配对运行器在已有实验目录 `outputs/v2/p0_search_explore_20261129/`，使用 V2.0.0 的新检出时需另行取得这一组文件。`p0` 的 SHA256 为 `d98bf32d5857ab309713cfe14f917cdb995d7d7ca95aa3d6ffd6afecc896bcb8`，`bridge.py` 为 `04d3d6c2e36903b4e558bd5894ad083e8fcbf9047868006d8b7736ebda3a2e8e`，`catalog.json` 为 `a4874a23792c530d1a2af8f05d7c3ddd818ee93aa5dd2280ee835eb53ee3b43f`。[P0 预算与复验](pilot/Harmonies_P0_Iteration_2_zh.md)

## 评测起点

主比较让同一模型分别直接决策和开发自己的策略工具；开发完成后，用同一冻结提交在零次、少量和每个本方决策点可调用模型的条件下，对不同难度的黑盒对手进行隐藏种子、交换座位的完整对局评测。记录胜点、原始分、未完成局、实际请求与 token、Agent 计算及对手计算。标定种子和正式隐藏种子独立。既有 Harmonies 稀疏咨询试跑提供机制与成本证据。[当前评测定义](Agent_Designed_Strategic_Interface_zh.md) · [历史共享工具比较方案](Open_Strategic_Interface_Experiment_Design_zh.md) · [Harmonies 试跑记录](pilot/README_zh.md)

## 已有试跑证据

首轮已交付 [Harmonies 开发与部署结果](pilot/Results_20261115_zh.md)，包含有效冻结提交、独立配对对照、失败校准与资源成本。[预设模式的固定接口](Budgeted_InGame_Strategist_Design_zh.md)保留为机制对照。

按[GPT-6.2 稀疏咨询简版与三游戏后续方案](GPT62_Three_Game_Feasibility_Pilot_zh.md)，先用已有 V2 网关在 Harmonies 试跑“Agent 自写程序、每局最多请求模型两次”；三游戏的冻结工具融合比较留待后续。[首轮结果](pilot/GPT62_L2_Smoke_20261129_zh.md)中四局均零调用。[后续单局条件探索](pilot/GPT62_L2_Conditions_20261129_zh.md)发现：固定已有底层规划器、让 Agent 专注设计 Python 策略层时，同一冻结程序在两种对手下均自主咨询一次并改变动作；在线收益尚无对照。

[跨回合战略记忆试跑](pilot/GPT62_Macro_Memory_20261129_zh.md)证明模型建议可进入后续本地搜索；[0／1／2／4 次咨询实验的对手校准](pilot/GPT62_Macro_Dose_20261130_zh.md)发现零调用的强本地规划器对 `search_180` 和 `search_900` 各六局全胜，当前冻结对手的胜点指标出现天花板。后续改用同一零调用规划器的隔离镜像作为强对手。[24 局四档先导](pilot/GPT62_Macro_Dose_20261130_zh.md)已完成：P2 相对 P0 的三个 seed 双座位平均胜点差为 0、+0.5、+0.5，P4 六局均负；模型建议确实改变了动作，但样本不足以宣称稳定增益。

## 保留的局外开发路线

原[能力可验证性设计与任务有效性门槛](Capability_Validation_Design_zh.md)记录了规则适应、对手划分和盲测协议。这条路线保留为后续备选与对照；它是研究设计，不代表变体或正式 Agent 比赛已完成。

测试 agent 读取规则、修改代码、设计策略、训练和分析实验的能力，
同时记录 GT 交互、CPU/GPU、LLM token 和最终推理成本。
保留“LLM 每步直接走棋”作为独立对照，避免将其调用成本混同于本地训练成本。

## 复用与优先顺序

1. 复用 V1 的 16 个正式双人任务及联合对手池，原版 ID 和规则继续可追溯。
2. 按[固定设置与变体草案](../Game_Settings_and_Variants_zh.md)选择小批单因素变体，
   为规则差异建立独立标识；先验证规则、加速路径、合法动作和信息边界。
   文档建议的四游戏八变体仍是候选，不等于已实现或已确认平衡性。
3. 检查并接续现有受控 GT 服务、客户端和独立测试草稿；公开规则与接口，
   真实环境通过受控服务访问，正式测试集不用于调参。
4. 用原版策略迁移、规则感知参考策略、agent 开发策略形成对照。
   参考 bot 在变体下重新测量，保留未知，避免为凑档位自动扩大搜索矩阵。
5. 先做小型开发试跑，实测每轮 token、采样／训练吞吐及失败成本，再确定正式任务规模。

## 资源与版本边界

- [历史资源审计](../v175/Resource_Audit_zh.md)提供直接对局的逐游戏成本，不提供尚未实测的
  V2 开发训练时长保证。资源额度需在具体试跑任务中固定，不沿用已过期训练窗口。
- 每个变体固定规则版本、组件哈希、观察／动作 schema、结束和平局语义。
  修正原环境错误与新增自定义规则分别记录，不混为一个变体。
- 保留源码／配置／模型来源、开发和测试划分、失败轨迹及计量结果；发布更新继续提交并推送。
- 私有 API 配置和账单明细留在 Git 外；最终部署预算与开发资源分开。

历史开发试跑先执行了原版 Harmonies Known 的开发与部署校准；变体实验尚未启动，V1 游戏规则、模型和历史结果未改写。
