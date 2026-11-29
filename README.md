# BoardGameBench

## V2.0.0：Agent 自主开发工具与黑盒对手评测

当前[任务定义](docs/v2/Agent_Designed_Strategic_Interface_zh.md)要求 Agent 在有限资源下自行开发搜索、学习或其他策略工具；V2.0.0 的 16 个白盒基线只在评测方充当黑盒对手，不向 Agent 提供代码、权重或规划接口。按游戏标定难度档后，在配对种子和座位上比较直接决策、同一冻结提交的零调用／少量调用／每步调用条件及实际成本。原有共享白盒工具和稀疏咨询试跑属于历史方案与机制证据。

[V2.0.0 策略清单、复跑入口和证据边界](docs/v2/README.md) · [评测任务定义](docs/v2/Agent_Designed_Strategic_Interface_zh.md)

2026-11-15 冻结 V1，标签 `v1-final`。参见[收尾清单、版本和产物边界](docs/V1_Closeout_zh.md)。

规则与后续变体：[17 款双人游戏的具体设置、覆盖边界与变体评测草案](docs/Game_Settings_and_Variants_zh.md)。
其中固定配置已经实现，变体仍是待实现建议；本次整理不修改游戏规则或启动实验。
预算参考：[三组工具直接对局的具体设置、逐游戏 token 与计算资源核算](docs/v175/Resource_Audit_zh.md)。

## V1 保留基线：V1.7.4 / 0.6.7 冻结联合对手池

冻结 16 个双人任务的 101 个启发式、学习和搜索策略配置，保留模型、源码与配置哈希，
提供统一调用及基于已有对局的强度／风格索引。本轮标定规模超出一轮并行检查的意图，
已按用户要求停止队列并取消追加评测；未完成和未拉开差距的项目明确保留为未知。
不训练新模型，不自动补测，也不强行为每款游戏填满低／中／高三档。

[策略池、调用与边界](docs/v174/Joint_Policy_Pool_zh.md) ·
[已有结果、成本与交付](docs/v174/Results_zh.md)

## 前一阶段：V1.7.3 / 0.6.6 搜索示范与 RL 自主探索

针对八个与强搜索有差距的双人任务，完成三小时内的搜索示范、学生局面补数、
完整公开输入 actor-critic 与多轮 PPO 探索。256 个新环境、双座位确认支持
Century Spice Road、Clever、Patchwork 的初步提升；其余五项未得到可靠胜率增益，
继续保留旧 baseline。Clever 的有效候选来自模仿初始化，后续 PPO 未稳定超过它。

[方法与恢复](docs/v173/Search_Guided_RL_zh.md) ·
[独立确认、900 秒搜索对照与成本](docs/v173/Search_Guided_RL_Results_zh.md)

## 前一阶段：V1.7.2 / 0.6.5 完整输入与独立搜索参考

为 16 个合格双人任务增加完整公开局面／动作编码、上下文 actor-critic、
隐藏状态重采样和累计决策预算下的真实终局 rollout。旧规则和 RL 权重保留；
本阶段没有训练新版 RL。

[方法、边界与恢复](docs/v172/Rich_Input_and_Search_Reference_zh.md) ·
[等价模拟与输入编码性能](docs/v172/Performance_zh.md) ·
[现有 RL 对长预算搜索的配对结果](docs/v172/Search_vs_RL_Results_zh.md)


## 前一阶段：V1.7.0 / 0.6.3 统一策略池 PPO

16 个双人任务使用同一套通用 actor-critic、终局胜负奖励与 A/B 训练流程，
Harmonies 也纳入通用方法。参见 [试跑方法与恢复说明](docs/v170/Policy_Pool_Pilot_zh.md)。
这一轮为每组最多一小时的流程试跑；V1.6.0 已交付策略继续保留。
先完成[采样与保存优化](docs/v170/Pipeline_Optimization_zh.md)，再扩展到
[全部环境的等价采样优化](docs/v170/Family_Sampling_Optimization_zh.md)。
用户已授权验证后自动续跑原 A/B 试验，沿用暂停时剩余预算，保留原模型与结果。

## 已交付：V1.6.0 / 0.5.2

新增 17 款固定原版双人配置的环境族，复用 Harmonies 并开发其余 16 款。
完成统一玩家观察、合法动作、状态恢复、启发式/CEM/PPO 对手和冻结配对评测。
15 款新环境完成策略训练，Harmonies 复用既有模型；16 款完成 512 新种子换位确认，
保留 80 个可搬移 bot。Five Tribes 保持研究态，其他规则边界按游戏披露。
独立 wheel 安装后，全部 17 环境和 80 个真实 bot 的调用验收通过。
[交付文件与启动](docs/v160/Delivery.md) ·
[最终成绩](docs/v160/Results.md) ·
[策略方法与限制](docs/v160/Methods.md) ·
[配置与覆盖边界](docs/v160/Family_Overview_zh.md) ·
[运行与恢复](docs/v160/Runbook.md)

这些是初始基准对手：新神经 bot 使用人工候选特征并优化终局胜负，固定启发式是
训练见过的对手类型，未以人类或独立强搜索标定。新种子成绩不能解释为最优水平。

## 已收尾版本：V1.5.1 / 0.4.39

2026-10-31 阶段收尾：完成 Harmonies 单人/双人任务开发，以及 Codex 在用户给定方向与
资源约束下的策略探索和直接试玩。固定研究版本标签为 `v1.5.1`。
[阶段总结、保留结果与后续边界](docs/Harmonies_Stage_Summary.md)。

完成当前会话 Codex 直接决策的 8 局单人和 8 局双人 Harmonies。单人均分 88.625、
最高 101；双人对冻结的网页 RL 对手 3 胜 5 负，均分 84.75 对 86.00。
保留全部动作、失误和精确重放；这是工具辅助的交互式小样本试玩，未统一决策时间。
[V151 逐局结果、方法与重放](docs/Harmonies_V151_Assistant_Play.md)。

新增动物/地形分解价值、候选排序和结果驱动的八小时反馈探索，保留已有基线。
[V150方法、资源边界与恢复](docs/Harmonies_V150_Eight_Hour.md)、
[V150已完成结果与限制](docs/Harmonies_V150_Results.md)。

新增价值引导的每次决策0.1/1秒搜索实验，复用专家数据、精确双人环境和价值训练。
在a227单卡拟合，CPU配对比较单步、短程、回合截断与终局rollout；只按实际结果
判断是否改进，不自动替换现有网页对手。[V149方法与启动](docs/Harmonies_V149_Value_Planning.md)。
已完成一轮新规划器数据反馈：剩余回报预测改善，但价值规划总分尚未超过同预算
终局rollout。[736局试验结果与限制](docs/Harmonies_V149_Results.md)。

以下保留各阶段历史说明，旧运行窗口均不自动续用。

从保留的V144自身分数模型继续，正式双人四路对照：纯自弈、固定对手、
动物布局势函数差分、自身经验回放。三轮按开发结果组合/消融，最后独立512环境确认。
新八小时窗口2026-10-23 01:16–09:16；原规则和真实总回报不变，不预称新模型更强。
[V145方法、自动迭代与恢复](docs/Harmonies_V145_Animal_Skill.md)。

修复评测进程反复创建、失败任务延迟重试及评测前更新未落盘的问题。
旧V144在第二轮失败，第三轮和独立512确认未完成；过期预算没有自动续用。
同权重小样本诊断提示，正式双人慢牌市下的动物布局是当前重要缺口，继续优先自身总分。
[V144.1修复、诊断与后续方向](docs/Harmonies_V144_1_Repair_and_Gap.md)。

正式双人中先优化自己的绝对分数，保留分差对照；比较历史对手和完整终局回报，
原计划三轮开发迭代、独立512环境换位确认，实际执行状态见上。规则和旧策略保留。
[V144八小时自主探索、数据与恢复](docs/Harmonies_V144_Own_Score.md)。

将课程强策略迁回正式双人：保持迁移初始行为，新增对手信息残差，双方共享策略共同学习。
比较当前/当前自弈与自身历史混合，对冻结起点及新策略互测；正式规则不变。
[V143迁移、自弈和恢复协议](docs/Harmonies_V143_Selfplay.md)。

先训练随机市场扰动下的自身布局，再进入博弈；新增独立13回合课程环境，
比较单人/双人权重初始化的自身得分PPO，只按总分选模型。正式单人、双人环境不变。
[V142实验协议与恢复说明](docs/Harmonies_V142_Random_Market.md)。

双人采样新增共享特征、合批推理与显式完整状态接续；规则、奖励和PPO目标不变。
[V141加速验证与恢复说明](docs/Harmonies_V141_Acceleration.md)。

新增独立双人Harmonies A面/base32环境及成熟单人技能初始化的自对局PPO。
[双人规则、方法、评测和资源约束](docs/Harmonies_V140_Duo.md)；
已实现不等于训练获胜，正式成绩以运行目录confirmation.json为准。

已交付独立单人推理Solver和可携带权重格式：新512局均分112.18；
32局单线程3秒协议全部自然结束，平均在线0.454秒。
[V138交付、产物与使用说明](docs/Harmonies_V138_Delivery.md)。
接下来按用户授权继续V1：双人A面/base32环境、复用加速及多人RL基线。

截至2026-10-22，Harmonies本轮参考策略探索已收尾。V137的四种方法、两个训练副本
完成相同512局独立确认；继续PPO均分112.10，目标选择与联合训练没有可靠超过它。
这是已继承专家知识和长期训练的学习型参考，不是从零PPO、高手人类或最优性声明。
[V137方法、最终结果与边界](docs/Harmonies_V137_Goal_Selection.md) ·
[实现状态](IMPLEMENTATION_STATUS.md) · [研究里程碑](CHANGELOG.md)

Git发布源码、配置、测试和文字报告，不包含`outputs/`中的模型权重与逐局原始产物。
V137的GPU批量完整局成绩不是单线程3秒部署成绩，
也不表示旧网页策略指针已更新。旧模型继续使用各自冻结源码，不绕过来源校验。

后续主线已调整为两人Harmonies竞争环境；暂不开展V2自主开发agent平台。
下文保留历史版本的命令和结果，不能当作当前研究模型的部署说明。

## V1.2.3 历史教师诊断

运行时 **0.4.5** 新增独立的 [候选剪枝与后续策略诊断](docs/V1_2_3_TEACHER_DIAGNOSTIC.md)：
冻结64个公开开发局面，检查全部合法根动作；对照原启发式、空间利用和动物图案规划，
发现阶段选出的动作使用独立随机未来复核，统计按源环境分组。
首轮32物理核、最长2小时，在旧实验释放CPU锁后启动；不停止旧任务，不更换线上策略。
这是局部诊断的实现与计划，不是完整局提升或最优性结论。

## V1.2.2 保留搜索基线

此前运行时 **0.4.4** 新增独立的 [Harmonies 搜索预算诊断](docs/V1_2_2_SEARCH_DIAGNOSTIC.md)：
原短搜索与“启发式模拟到终局”在1/4/16/64倍采样下作固定开发集对照，
保留真实耗时、模拟步数、搜索种子波动和失败/未完成格。CPU后台实验按绝对截止时间停止，
不超过目标机器一半物理核；不更换 PPO、不使用测试集、不自动更新线上策略。
此版本发布实现与冻结实验计划，不预先声称高预算更强或已接近最优。

## V1.2.1 保留研究线

此前新增独立的 Harmonies RL 研究线（运行时 **0.4.3**）：E00/E01/E10/E11 四格对照、
新的开发/确认/测试划分、真实动作数检查点和后台持续训练。
另提供 `*_T16` 匹配重跑：固定16局批量采样、多进程环境和独立开发评测队列。
其余研究路线明确保持 planned；采样加速不是更强策略的性能结论。
[2026-10-04 开发集结果与已知停止问题](docs/V1_2_1_RESULTS_20261004.md)：
E00_T16 三种子1000万动作开发均分81.33，旧PPO72.87；确认/最终测试未运行。
0.4.3 以显式 `*_T16_F64` 数值变种修复已复现的批大小概率漂移，保留原检查门槛；
可从停止批次的新目录审计续训，不覆盖历史结果、不保证无限运行永不出错。
[数值修复与恢复证据](docs/V1_2_1_NUMERICS.md) ·
[V1.2.1 实现与运行手册](docs/V1_2_1_RUNBOOK.md) ·
[Lthroughput 吞吐报告](docs/V1_2_1_THROUGHPUT.md) ·
[研究计划](docs/Harmonies_RL_Experiment_Plan_zh.md)

旧 V1.2 发布与网页不自动改变；历史模型仍应使用对应冻结源码，不能关闭源码校验。
以下为保留的 V1.2/V1.1 说明，历史预算与训练结果不代表新研究线已完成。

## V1.2 历史平台

可游玩、可训练、可复查的单人棋盘游戏平台。三个游戏共用 Python 规则引擎、Runner、
源码绑定 checkpoint 和本地网页。V1.2 对应包版本 **0.4.0**；不增加新游戏或自主 agent 框架。

V1.2 新增压缩动作编码、可恢复 PPO/搜索蒸馏、父进程限时计分，以及一张 GPU + 八核、
总计四小时的后台试验和验证门控发布。实验结果以实际产物为准，不预设能力达标。
[V1.2 运行手册](docs/V1_2_RUNBOOK.md) · [固定试验计划](configs/v12_plan.json)
下文 V1.1 成绩属于历史完整终局协议，不能直接当成 V1.2 限时成绩。

| 游戏 | 固定规则 |
| --- | --- |
| Micro Tiles | 3×3 三色、双候选、邻接与整行奖励 |
| Take It Easy! | 19 格、27 种牌、三个方向成线 |
| Harmonies | 单人 A 面 23 格、基础 32 动物、120 枚有限资源 |

[实现、结果与验收报告](IMPLEMENTATION_STATUS.md) ·
[V1 review](docs/BoardBench_V1_Review.md) ·
[原始规则规范](docs/v1_handoff/BoardBench_V1_Agent_Handoff/README.md)

## 安装与直接游玩

**和双人学习策略对战**（当前工作区已保留 V147 `r2_continue` 权重）：

```bash
cd /datapool/data3/storage/ruihan/code/boardgame
.venv-train/bin/python -m boardbench serve --config configs/harmonies_duo_play.json --port 8765
```

VS Code 连接这台启动网页的服务器，在 **Ports / 端口** 中转发 `8765`，
然后在本地浏览器打开 http://127.0.0.1:8765。
端口占用时把命令中的 `--port` 改为 `8766` 并转发对应端口。
页面显示双方棋盘和共享市场，可选先后手；电脑自动完成自己的回合。
选资源组 → 选颜色 → 点高亮格放置；动物牌可在回合中穿插拿取和放置，
操作完成后点“结束回合，让电脑走”。不保存对局，无需 GPU，也不运行搜索。

此配置固定使用 `outputs/v147/explore_20261023_a/learning_b/rounds/r2/continue/best_policy.pt`，
启动时检查 SHA256。权重不在 Git 中；只有源码的新克隆还需要该文件及下述训练环境依赖。

Python 3.10+、Linux。引擎、随机、启发式、搜索及基础网页只用标准库：

    python3 -m venv .venv
    .venv/bin/python -m pip install -e '.[dev]'

PPO、模仿学习及其推理需要 PyTorch/NumPy：

    python3 -m venv .venv-train
    .venv-train/bin/python -m pip install -r configs/requirements-train-tested.txt
    .venv-train/bin/python -m pip install -e '.[dev]'

本工作区已有 .venv-train，通过 --system-site-packages 只读复用已安装的
PyTorch 2.4.1+cu121 / NumPy 1.26.4，没有修改基础环境。使用显式 Python 路径。

在项目根目录运行：

    .venv-train/bin/python -m boardbench serve --config configs/harmonies_v12_play.json

浏览器访问 http://127.0.0.1:8765；页面内切换三个游戏。
服务只监听启动主机的 loopback。远程使用 VS Code Ports 或 SSH 将**这台主机**
的 127.0.0.1:8765 转发到本地；转发端口被占用时可换本地端口，不能转发另一台训练节点。

页面支持手动游玩、提示/拒绝、策略单步与自动接管、暂停、精确存档恢复、
同初始随机条件挑战和双方回放。Harmonies 可在资源放置之间拿牌、放动物，
完成卡释放槽位；存档保留卡片进度、棋盘动物和待放资源。

V1.2 新配置读取 outputs/v12/current.json，后台验证通过后开新局即可使用新版本。
完整交付包包含真实权重；Git 只发布源码。旧 outputs/v11 绑定 V1.1 源码，需使用旧
源码副本，或按 V1.2 手册显式导入；不能直接绕过源码检查加载。
没有策略目录时显示“内置配置，未评测”的方法，不伪装成已训练模型。
存档在 runs/ui_saves/；服务端私有供给不会进入策略观测。

## V1.1 的方法与实验边界

保留五类以内的方法：随机、启发式、预算搜索、PPO，以及 Micro/TIE 的**启发式模仿学习**。

- PPO 不使用教师动作。Micro/TIE 的共享动作评分网络使用公开的相同/冲突/空位计数、
  线长度与当前牌数值；局部输入宽度 12/16，隐藏层 64。价值网络读取全局特征。
  这些是人工设计的表示，因此必须与同表示的未训练网络比较。
- Harmonies PPO 保留两层 128 的平坦 MLP。环境本身仍使用原来的有限数值接口和合法 mask；
  神经策略另有严格版本化的 flat_mlp/action_mlp 元数据，验证/导出不猜测网络宽度。
- 模仿学习用启发式生成软动作目标，训练状态由 80% 启发式/20% 随机动作采集。
  推理仅调用真实网络权重，不调用教师。它是监督学习对照，不记为纯 RL 收益。
- PPO 用完整局 Monte Carlo 优势，gamma=lambda=1；训练的 score-delta 奖励总和等于
  缩放后的终局分。评测只用真实终局分。训练采样，评测/UI masked argmax。
- 搜索每步重新规划，不会跨局自动学习。预算记录候选数、采样数、模拟步上限、
  深度单位 atomic_action/turn 和叶估值。turn 是目标完整回合数，不保证预算足够；
  验证日志记录实际达到目标的 rollout 数。
- 搜索从公开剩余资源独立采样未来；观测不含真实 seed/RNG/供给顺序。接口面向可信代码，
  不承诺对恶意 Python 策略隔离。

实验计划在 configs/v11_plan.json：训练种子 811/812/813；
验证 5000000..5000063，最终测试 6000000..6000127。
每次训练至多 900 秒（在 batch 边界检查），Micro/TIE PPO 16384 局、
Harmonies PPO 8192 局，模仿学习 1024 局。旧 V1 测试集只保留为历史参考。
不得把多个测试局当作独立训练重复，也不得将不同测试集的均分直接当配对提升。

验证保留所有来源 run 和 checkpoint，逐 run 选择最佳进度；不只报告最好的训练种子。
每个来源在评测前检查任务、规则、架构及 train 与主 validation/test 是否有交集。
ID 由 run 内容摘要和 checkpoint 阶段组成，移动目录不改变身份，同名阶段不会静默丢失。
选中的模型和对应未训练对照一起冻结，最后才在新测试集运行。

## 复现实验

以下输出路径必须不存在。已有交付包时无需重复生成；重跑要使用新目录或干净源码副本，
不要覆盖旧实验。训练前确认 GPU 无其他进程；启动器不会停止或驱逐既有任务。

    .venv/bin/python scripts/prepare_v11.py
    bash scripts/launch_v11_job.sh 1 micro-ppo-811 .venv-train/bin/python -u -m boardbench.training --config outputs/v11/experiment_plan/micro_tiles_ppo_811.json --out outputs/v11/micro_tiles/ppo_811

配置矩阵包含全部三个种子的任务。模仿学习使用 -m boardbench.imitation。
scripts/run_v11_queue.py 可在一张已检查空闲的卡上依次执行矩阵中的独立任务。
命名 tmux 和 tee 日志保存在 logs/v11/；多卡用于独立任务，不是分布式训练。

通用验证/测试入口（将路径替换为实际新 run）：

    .venv-train/bin/python -m boardbench.benchmark validate --task micro_tiles --training TRAIN_RUN --extra-training EXTRA_RUN --search-config configs/v11_plan.json --retain-runs --workers 4 --out VALIDATION_OUT
    .venv-train/bin/python -m boardbench.benchmark test --selection VALIDATION_OUT/selection.json --policies POLICIES_OUT --workers 4 --shard-size 32 --out TEST_OUT

--extra-training 可重复。并行验证有源码一致性检查；最终评测要求运行源码与冻结验证一致。
分片测试仍调用同一个 Runner，每局独立恢复策略；保留各 shard 的原始 episodes/events，
不把改写拼接的日志冒充原始日志。aggregation.json 明确列出分片和种子覆盖。
本轮导出后运行 scripts/label_v11_policies.py，将页面标签缩短为方法与种子，避免手机
下拉框被长标签撑宽；只改显示 label，完整局数、来源和权重摘要保留在 manifest 中。

产物布局：

| 路径 | 内容 |
| --- | --- |
| outputs/v11/experiment_plan/ | 实验计划、摘要及每个 run 的配置 |
| outputs/v11/micro_diagnostic_a/ | 固定 8 局诊断、失败/改善曲线及采样/argmax 对比 |
| outputs/v11/<game>/ppo_* / imitation_* | 配置、数据划分、全部权重与训练时源码 |
| outputs/v11/<game>/validation/ | 每个候选逐局结果与冻结选择 |
| outputs/v11/<game>/policies/ | 来源记录、配置、模型、源码绑定 checkpoint |
| outputs/v11/<game>/test/ | 新测试集的原始 Runner 分片与统计 |
| outputs/v11/report.json | 三训练种子汇总、配对差、分项得分与全部训练成本 |

scripts/report_v11.py 从原始日志重算报告。训练种子间标准差和固定模型的环境种子配对区间
分开报告；配对区间采用均值 ± 1.96 × 样本标准差 / sqrt(n)。
Harmonies 额外报告地形、动物分、动物放置和完成卡数。纯 solver 时间、Runner 单局
wall time、模型加载及前期训练成本不混为一项；并行度明确记录，不宣称整体加速。

## 验收、恢复与历史版本

    .venv-train/bin/python -m pytest -q
    PLAYWRIGHT_BROWSERS_PATH=.browser-cache .venv/bin/python scripts/browser_v11_animals.py --out runs/animal_browser_new
    PLAYWRIGHT_BROWSERS_PATH=.browser-cache .venv/bin/python scripts/browser_v1_check.py --server-python .venv-train/bin/python --out runs/browser_new
    .venv-train/bin/python scripts/verify_v11_portable.py --artifacts outputs/v11 --out runs/portable_new

浏览器工具需可选 browser 依赖和 Chromium。动物定向测试用库存守恒的受控初始供给，
所有后续动作都经过真实引擎合法检查；通过实际按钮操作验证，不新增后门 API。
迁移检查复制源码和 checkpoint，在新 venv、新目录、隔离 Python 中重放全部训练策略，
比较动作和完整观测，核对父产物与副本未变。复用已安装数值依赖，不声称空系统复现。

标准 wheel 构建需要 pyproject 声明的 setuptools，使用隔离构建；
无需 Torch 即可运行引擎和非神经策略。完整源码绑定 checkpoint 创建/恢复使用 editable 安装。

游戏存档与 Solver checkpoint 不同。当前训练入口仍是新训练，不提供优化器级续训；
已有 checkpoint 支持推理恢复。不要绕过源码或内容哈希检查。
V1 老策略须用各自的源码副本或旧交付包运行，不能直接塞入新版策略目录。

V1 已冻结的源码、权重、原始记录和 ZIP 保持不变：
[V1 用法](docs/V1_README.md)、[V0 用法](docs/V0_README.md)。
动物牌数据和末袋裁定沿用交接包，没有改写规则来提高成绩。无 SOTA 或普遍难度分级声明。

完整 V1.1 包包含真实权重、原始实验记录、浏览器截图和逐文件 SHA-256 清单：

    .venv/bin/python scripts/package_v11.py --out deliverables/boardbench-v1.1-review-new.zip
