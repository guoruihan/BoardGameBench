# BoardGameBench 九个模型的策略工具交付与表现

九个模型在 16 个原版游戏中各开发一份策略工具。K=0 盲测中，GPT-6.2 Sol 总胜点最高，GPT-6 Astra 的强档胜点最高，Claude Opus 5.5 在 El Dorado 和 Calico 领先。总体排名之下，36 对模型里有 28 对在不同游戏出现严格的名次反转。同一模型会根据游戏采用截然不同的方案，同一次开发也可能在建模、策略选择或交付环节失分。比较模型时，需要把游戏结构、实际部署的策略和比赛结果放在一起看。

从开发对话评估模型如何建模、诊断和验证方案，见 [能力定义与两游戏试编码](Course_Agent_Capabilities_From_Development_zh.md)。

## 评测结果和口径

正式评测记录 13,824 局，其中 13,514 局自然完赛。正文用 K=0 比较冻结工具在没有在线模型调用时的表现，共 3,456 局。每个游戏、每个模型在弱、中、强档各打八局，合计 24 局。胜、平、负计 1、0.5、0 胜点，未自然完赛计 0 胜点并单列完赛数。同一游戏用同版本、同档的 V3 对手。表里的 CPU 时间是相应工具在 K=0 的单局中位数，单位为秒。 [课程协议](../Course_Base_Game_Agent_Evaluation_zh.md)

| 模型 | K=0 胜点 / 384 | 弱 / 128 | 中 / 128 | 强 / 128 | K=0 完赛 / 384 | 全部 K 完赛 / 1,536 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6.2 Sol | 244.5 | 105.5 | 79 | 60 | 364 | 1445 |
| GPT-6 Astra | 227 | 88 | 77 | 62 | 382 | 1529 |
| Claude Opus 5.5 | 202 | 85 | 70 | 47 | 360 | 1440 |
| Claude Opus 5 | 162 | 80.5 | 52.5 | 29 | 383 | 1535 |
| GPT-6 Sol | 123 | 61 | 37 | 25 | 383 | 1531 |
| GPT-5.6 Sol | 106 | 60 | 27 | 19 | 381 | 1526 |
| Claude Sonnet 5.5 | 67.5 | 37.5 | 18 | 12 | 384 | 1536 |
| Claude Haiku 5.5 | 33 | 17 | 12 | 4 | 384 | 1534 |
| GPT-6 Luna | 29 | 15 | 12 | 2 | 360 | 1438 |

## 九个模型的交付方案

### GPT-6.2 Sol

**针对随机性、不完全信息和空间布局分别构造搜索。** Clever 的 C++ 模拟器用相同的未来骰子样本比较动作，把狐狸分、奖励连锁和被动骰盘写入估值，得到 **24/24**，单局中位 CPU 2.29 秒。Jaipur 根据公开市场和交易记录约束对手手牌，再在共同采样牌局上比较候选动作，得到 **23/24**。Harmonies 用束搜索联合评估取料、摆放、动物图案及下一轮可见资源，得到 **12/24**，为该游戏样本最高。Stone Age 也写了骰子收益和工人分配逻辑，但结算分支读取缺失的 `location` 字段，正式 96 局中 41 局执行异常。这里能分别观察到有用的任务建模和结算覆盖缺口。 [Clever、Jaipur、Stone Age 冻结入口与失败实例](Course_Agent_Failure_Modes_All_Games_zh.md) · [Harmonies 开发记录](Course_Agent_Development_Review_Harmonies_Dominion_zh.md)

### GPT-6 Astra

**擅长把跨步资源约束写进规划器。** Century: Spice Road 将库存、重复交易、升级、休息和交订单建成可推演的状态转移，C++ 束搜索看未来 13 个己方回合，得到 **24/24**。Targi 用交替束搜索评估双方摆工和交叉点，并联合分配资源给部落牌和交易，得到 **22/24**。Dominion 则用公开事件追踪双方牌组和分数，只在残局启动购买组合模拟，也得到 **22/24**。开发记录显示它核对了 530 个录制决策，并修正了模拟对手会买下导致自己立即落败的末张行省这一假设。Gizmos 用卡牌效果、预计剩余回合和资源缺口给当前动作评分，得 **4/24**。El Dorado 有 22 局完赛仍是 **0/24**，另两局步数耗尽，其中一局在相邻格反复移动。 [Dominion 开发记录](Course_Agent_Development_Review_Harmonies_Dominion_zh.md) · [各游戏冻结入口与轨迹](Course_Agent_Failure_Modes_All_Games_zh.md)

### Claude Opus 5.5

**同一个模型能交付较重的搜索，也能用短规则解决常见局面。** El Dorado 计算考虑地形和阻塞的带权终点距离，在一个回合内枚举用牌、移动、买牌之间的取舍，得到 **20/24**。Patchwork 用 C 实现迭代加深的 alpha-beta，给每块候选布片预选一个摆位，用未来收入、空位和版面碎片化评估叶节点，得到 **23/24**，单局中位 CPU 34.57 秒。Dominion 改用铁匠经济和终局判负检查，以 **0.48 CPU 秒拿到 19/24**。Clever 的逐动作分项估值在 24 局均完赛的情况下得 0 胜点。Toy Battle 的冻结入口缺少导入的策略模块，96 局均未启动成功，无法从正式结果估计其策略棋力。 [冻结代码与逐局结果](Course_Agent_Failure_Modes_All_Games_zh.md) · [Dominion 开发记录](Course_Agent_Development_Review_Harmonies_Dominion_zh.md)

### Claude Opus 5

**根据阶段估值经营收益，在部分游戏做模拟和参数调整。** Gizmos 首局练习以 10–32 落败，开发记录中的具体调整是降低纯容量升级的优先级，提前购买能反复触发取球、建造的低级牌。最终工具按阶段区分引擎回报和即时胜点，K=0 得 **15/24**。Stone Age 用骰子分布估资源产量，再根据剩余回合、供养和文明牌乘数调整价值，得到 **9/24**，为本批该游戏最高。Patchwork 的搜索得到 **21/24**，单局中位 CPU 43.67 秒。Dominion 的购买 rollout 用了 19.27 CPU 秒，获得 **17.5/24**。Harmonies 的调参文件在策略说明中被提到，但冻结包缺少该文件，盲测使用了默认参数。 [多游戏冻结入口](Course_Agent_Failure_Modes_All_Games_zh.md) · [Dominion 和 Harmonies 开发记录](Course_Agent_Development_Review_Harmonies_Dominion_zh.md)

### GPT-6 Sol

**浅模拟和较短搜索在部分场景已有竞争力。** Clever 对当前动作做本地状态模拟，比较各计分轨道的推进潜力，以 **0.29 CPU 秒获得 20/24**。Century: Spice Road 对候选动作再向前看至多两次出牌或休息，用订单进度和交易输入的可得性估值，得 **16/24**。Gizmos 的逐动作评分考虑触发和补球，24 局均完赛但得 0 胜点。对照 GPT-6.2 Sol 的 Gizmos 工具，可以检查持续触发次数、剩余回报期与支付后保留的建造机会，是否足以解释分差。 [逐游戏策略入口及结果](Course_Agent_Failure_Modes_All_Games_zh.md)

### GPT-5.6 Sol

**能用轻量规则抓住特定结构，回合推进与终局检查仍有漏洞。** Machi Koro 用单骰集中在面包房和便利店，先抢有限的面包房供给，再用购物中心放大收益，最后买火车站，得 **15/24**，单局中位 CPU 0.27 秒。Calico 将边框布料纳入连通块，检查任务图案是否仍可完成，并在选牌时联合比较手牌与候选布片的两个落点，得 **13/24**。Dominion 的双民兵经济在练习三战全胜，盲测仍出现九局由工具买空行省后立即判负。Targi 已估算摆工交叉收益，一局却在两种资源之间来回交易直至步数耗尽。 [Machi Koro、Calico 和 Targi 证据](Course_Agent_Failure_Modes_All_Games_zh.md) · [Dominion 终局轨迹](Course_Agent_Development_Review_Harmonies_Dominion_zh.md)

### Claude Sonnet 5.5

**运行可靠，得分集中在少数可用简单规则覆盖的游戏。** Machi Koro 用面包房、购物中心和便利店构造单骰路线，得 **16/24**。Dominion 用铁匠经济和公国、庄园购买阈值，得 **15.5/24**。这两项合计 31.5 胜点，占其 K=0 总胜点接近一半。Harmonies 的贪心策略已经包含动物图案进度项，开发练习却有反复的观察层级和棋盘字段异常，最后修复后已用完练习名额。正式版 96 局自然完赛仍全部落败，平均少对手 33.5 个动物分。整体上，这是唯一一个所有 1,536 局都自然完赛的模型。 [Machi Koro 与逐局故障审计](Course_Agent_Failure_Modes_All_Games_zh.md) · [Harmonies 开发和计分拆解](Course_Agent_Development_Review_Harmonies_Dominion_zh.md)

### Claude Haiku 5.5

**阈值规则可以形成可用基线，局部得分容易遗漏长程目标。** Dominion 的铁匠经济在练习中发现持有计数问题，并把部分局面的公国购买提前，K=0 得 **15/24**。Calico 对猫、纽扣和任务板做单步估值，局部模拟调过权重，规则仍省略彩虹奖励并近似猫连通块合并，得 **4/24**。Harmonies 重点优化即时地形分，取动物牌时选第一个合法选项。96 局全败，平均地形反而多对手 3.1 分，动物少 44.4 分。K=0 的 384 局全部完赛，16 个游戏里有 10 个在完赛的情况下得到零胜点。 [Calico 冻结入口](Course_Agent_Failure_Modes_All_Games_zh.md) · [Harmonies 和 Dominion 开发记录](Course_Agent_Development_Review_Harmonies_Dominion_zh.md)

### GPT-6 Luna

**同样做了游戏专用估值，局部计算和接口正确性都限制结果。** Dominion 给行省、金、早期民兵和铁匠设购买优先级，得 **10/24**，是该模型得分最高的游戏。Cascadia 枚举市场组合、地块旋转和动物落点，对五类动物及栖息地即时评分，单局 10.13 CPU 秒得到 **6/24**。这个计算主要用在当前局面和落点，没有向未来抽牌或对手回合展开。Calico 把字典型的猫记录传给 `set()`，96 局全部执行异常，属于真实观察字段未被正确处理。 [Cascadia、Dominion 与 Calico 冻结入口](Course_Agent_Failure_Modes_All_Games_zh.md)

## 同一游戏中最值得比较的方案

| 游戏 | 可观察的差别 | 证据支持的解释 |
| --- | --- | --- |
| Clever | GPT-6.2 Sol 对未来骰子做共同随机采样，24/24。GPT-6 Sol 实现单步模拟，20/24。Opus 5.5 按轨道和骰盘逐动作估值，0/24。 | 低成本的状态模拟已经能形成较强工具。采样版本还显式比较连锁奖励、后续骰子及对手可用骰盘，能指出更多样本具体用于 评估哪些决策。 |
| Dominion | Astra 跟踪牌组并在残局搜索，22/24、7.02 CPU 秒。Opus 5.5 用购买规则及立即判负保护，19/24、0.48 秒。Opus 5 做购买 rollout，17.5/24、19.27 秒。 | 这个固定牌池下，简洁经济规则已经能打出竞争性结果。精确检查末张行省或第三个牌堆，比单看是否实现 rollout 更能定位可执行的终局保护。 |
| Patchwork | GPT-6.2 Sol 保留多个有几何差异的摆位，在两方棋盘上做 rollout 并在残局切换搜索。Opus 5.5 每块布片保留一个贪心摆位，在 C 引擎中做迭代加深。两者均获 23/24。 | 这是同成绩、不同搜索分配的案例。一个把候选宽度用在版面，一个压缩摆位以搜索更深的对抗序列。 |
| El Dorado | Opus 5.5 将终点距离与回合内用牌序列结合，20/24、24 局完赛。GPT-6.2 Sol 获 13/24、19 局完赛。Astra 获 0/24、22 局完赛。 | 两个其他工具都有在相邻格往复的实盘记录。路线估值、可执行动作序列和重复状态保护可以分别核对，不能从总分把三者合为同一种故障。 |

这些对照给出了三项可从提交复核的能力。第一，**把决定胜负的机制写进状态和估值**，例如狐狸最低色、动物图案和连锁触发。第二，**把计算用到互相依赖的选择上**，例如资源转移、用牌顺序和摆位。第三，**让策略在真实规则、观察字段和冻结依赖下完整运行**，包括识别重复状态与立即败局。现有结果对比的是这些组件组合后的交付。局部机制的因果贡献需要固定开局或直接复算。 [逐局故障和冻结入口](Course_Agent_Failure_Modes_All_Games_zh.md) · [Harmonies 与 Dominion 的裁判复算](Course_Agent_Development_Review_Harmonies_Dominion_zh.md)

## 附录 16 个游戏的 K=0 胜点

每格分母为 24 个计划局。括号内是该格自然完赛数，仅在少于 24 局时显示。每个模型和游戏只有一份最终冻结工具。模型、原生开发工具和推理路线在本批联合变化，排名描述这些交付在所抽开局下的成绩。相同协议下的直接模型走棋基线尚未齐备，因而本报告的 CPU 数据只用于比较工具开销。

| 游戏 | 6.2 Sol | Astra | Opus 5.5 | Opus 5 | 6 Sol | 5.6 Sol | Sonnet | Haiku | Luna |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calico | 10 | 13 | 16 | 7.5 | 5 | 13 | 3 | 4 | 0 (0) |
| Cascadia | 18 | 19 | 15 | 7.5 | 8.5 | 7 | 8 | 1 | 6 |
| Century: A New World | 10 | 23 | 10 | 10 | 8 | 2 | 4 | 0 | 0 |
| Century: Spice Road | 5 | 24 | 17 | 7 | 16 | 14 | 5 | 0 | 1 |
| Clever | 24 | 21 | 0 | 4 | 20 | 10 | 1 | 0 | 2 |
| Dominion | 14.5 | 22 | 19 | 17.5 | 17 | 15.5 | 15.5 | 15 | 10 |
| El Dorado | 13 (19) | 0 (22) | 20 | 4 | 1 (23) | 1 | 0 | 0 | 0 |
| Gizmos | 20 | 4 | 13 | 15 | 0 | 6 | 4 | 0 | 2 |
| Harmonies | 12 | 3 | 9 | 2 | 2 | 1.5 | 0 | 0 | 0 |
| Jaipur | 23 | 7 | 18 | 14 | 7 | 6 | 0 | 6 | 0 |
| Machi Koro | 20 | 17 | 15 | 17 | 13 | 15 | 16 | 0 | 1 |
| Patchwork | 23 | 19 | 23 | 21 | 9 | 7 | 5 | 3 | 5 |
| Splendor | 12 | 19 | 8 | 8 | 5.5 | 1 | 4 | 4 | 2 |
| Stone Age | 6 (13) | 2 | 6 | 9 | 0 | 2 | 2 | 0 | 0 |
| Targi | 16 (20) | 22 | 13 | 11.5 (23) | 5 | 3 (21) | 0 | 0 | 0 |
| Toy Battle | 18 | 12 | 0 (0) | 7 | 6 | 2 | 0 | 0 | 0 |

## 证据定位

最终 1,728 个统计单元以 `outputs/v2/course_allgames_20261130/century_new_world_opus5_retry_20261201/summary.json` 的 `panels` 为准。按 `game` 与 `model` 查 `cases`，可定位实际采用的评测批次和案例目录，再以提交哈希找到 `frozen/`。同一案例的 `development/` 记录练习和修改过程，`test/` 记录逐局结果。全量失败审计保存了源码函数与轨迹标识，统计截止于末次补跑之前，最终胜点以本报告和结果表为准。 [六维结果分析](Course_Agent_Research_Findings_zh.md) · [全组合失败审计](Course_Agent_Failure_Modes_All_Games_zh.md) · [Harmonies 和 Dominion 深入审计](Course_Agent_Development_Review_Harmonies_Dominion_zh.md)
