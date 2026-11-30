# BoardGameBench 课程评测 144 组合失败模式分析

快照覆盖九个模型及 16 个原版游戏。143 个组合已结束正式赛程，记录 **13,728** 局，自然完赛 **13,418** 局，其余 **310** 局保留失败终态。本报告逐组合核对冻结哈希、完整赛程、开发结果和咨询回执，并抽查非完赛轨迹。跳过了诊断验收局。

## 跨环境发现

- 正式终态为 complete 13418、cpu_limit 2、execution_error 233、step_cap 73、unresolved_rule 2。Calico Luna 的观察字段类型、Toy Battle Opus 5.5 的启动依赖、Stone Age GPT-6.2 Sol 的结算字段，代表不同执行故障。两笔 unresolved_rule 属于裁判规则边界。
- 合法动作也可以使程序失去进展。El Dorado 提交在相邻格往复，Targi 提交在可反向交易的资源之间循环。下面保留核实过的实例和步数上限。
- 227 条已写入的开发结果涵盖首批、扩批和补跑。缓存恢复沿用原策略。早期未冻结与最终部署失败分别计量。
- 咨询回执汇总为 account_frozen 15、calls 81、input_count_http_429 12、model_output_truncated 1199、ok 696、request_timeout 9、upstream_dns_failure 31、upstream_http_429 58。请求回执、计量调用和实际采纳属于不同事件。各 K 采用独立开局；零调用符合可选咨询题意，各档胜点变化只作描述。
- 自然完赛后的棋力不足用胜点信号定位。各游戏的策略解释列为复核假设。源码锚点只指明需检查的策略分支，因果判断以日志、轨迹和同状态复算为准。

每个已评测组合计划 96 局，即弱、中、强三档各在 K=0/1/2/4 下打八局。胜、平、负计 1、0.5、0。表中 K=0 三个值按弱／中／强排列，括号为不足八局时的完赛数。强档合并所有 K，分母是实际自然完赛数，计划值为 32。CPU 是 K=0 全部已记录局的每局中位数。入口锚点的行号相对冻结 main.py。

Century A New World × Claude Opus 5 的末次定向补跑在截止检查时记录 82/96 局，保留为 evaluation_in_progress，阶段数据不进入正式结果。

## 咨询输出预算与截断

下表列出所有实际发起咨询的已完成组合。预算取自冻结 Python 程序中可定位的字面值，动态或间接参数留空。可用是网关报告成功，采纳和胜点增益仍需对照。

| 游戏 | Agent | 源码输出上限 | 成功返回 | 输出截断 | 其他回执 |
| --- | --- | --- | ---: | ---: | --- |
| calico | gpt-5.6-sol | 32 | 0 | 70 | input_count_http_429 1、upstream_dns_failure 1 |
| cascadia | gpt-5.6-sol | 32 | 0 | 152 | account_frozen 9、input_count_http_429 1、request_timeout 5、upstream_http_429 1 |
| century_a_new_world | claude-opus-5-5 | 需追踪调用 | 164 | 0 | input_count_http_429 3、upstream_dns_failure 1 |
| clever | claude-opus-5 | 16 | 0 | 145 | calls 81 |
| dominion | claude-opus-5 | 16 | 0 | 70 | request_timeout 1、upstream_dns_failure 1 |
| gizmos | claude-opus-5 | 300 | 101 | 35 | upstream_dns_failure 1 |
| gizmos | gpt-5.6-sol | 80 | 26 | 115 | input_count_http_429 3 |
| harmonies | claude-opus-5 | 2000 | 50 | 0 | upstream_http_429 22 |
| jaipur | gpt-5.6-sol | 32 | 0 | 133 | upstream_http_429 35 |
| patchwork | claude-opus-5 | 256 | 84 | 30 | upstream_dns_failure 6 |
| splendor | gpt-5.6-sol | 64 | 0 | 144 | account_frozen 6、input_count_http_429 2、request_timeout 3 |
| targi | claude-opus-5 | 256 | 49 | 97 | upstream_dns_failure 21 |
| targi | gpt-5.6-sol | 32 | 0 | 163 | 无 |
| toy_battle | claude-opus-5 | 400 | 100 | 3 | 无 |
| toy_battle | gpt-5.6-sol | 64 | 122 | 42 | input_count_http_429 2 |

例如 Clever 和 Dominion 的 Opus 5 使用 16 token，合计 215 次截断且零成功回执。Toy Battle 的同一模型使用 400 token，有 100 次成功、3 次截断。不同游戏的提问、负载与时机并不匹配，可以将输出预算作为失败诊断，不能由这三组推导统一阈值。

## calico

自然完赛 768/864 局。猫、纽扣和任务板共享格子。可按三类分数复查布局是否过早堵上高价值图案。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 1／3／0 | 2/32 | 0.53 | 弱档 K=0 至多 2 胜点。早期未冻结 1 次。evaluate:106。 |
| claude-opus-5 | 96/96 | 2.5／5／0 | 7/32 | 0.42 | 强档完整局胜点率至多 25%。早期未冻结 2 次。模块 calico_core.py、policy.py。 |
| claude-opus-5-5 | 96/96 | 8／2／6 | 18/32 | 14.65 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。模块 sim.py、engine.py、tune.py。 |
| claude-sonnet-5-5 | 96/96 | 2／1／0 | 1/32 | 0.94 | 弱档 K=0 至多 2 胜点。早期未冻结 1 次。choose:85。 |
| gpt-5.6-sol | 96/96 | 6／4／3 | 13.5/32 | 5.19 | K=0 从弱档到强档少至少 3 胜点。咨询 input_count_http_429 1、model_output_truncated 70、upstream_dns_failure 1。记录回退 72 次。早期未冻结 1 次。tile_on_board_score:147、placement_score:163、board_value:84。 |
| gpt-6-astra | 96/96 | 5／6／2 | 10/32 | 0.56 | K=0 从弱档到强档少至少 3 胜点。早期未冻结 1 次。value:23。模块 baseline.py、engine.cpp。 |
| gpt-6-luna | 0/96 | —／—／— | — | 0.73 | execution_error 96。把字典形式的 cats 记录传入 set()。_score_potential:14、_choose_goals:75。 |
| gpt-6-sol | 96/96 | 2／1／2 | 5/32 | 1.11 | 弱档 K=0 至多 2 胜点。eval_board:109、goal_value:45、group_value:69。 |
| gpt-6.2-sol | 96/96 | 5／3／2 | 7/32 | 0.64 | 强档完整局胜点率至多 25%。value:60。模块 search.cpp。 |

- gpt-6-luna 的 middle-k0-00 为 execution_error，记录 15 步。同类记录的异常签名为 TypeError: unhashable type: 'dict' × 96。

## cascadia

自然完赛 864/864 局。地块与动物的选择相互制约。可拆分栖息地与动物类别计分，检查先后两步是否协调。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 1／0／0 | 0/32 | 0.39 | 弱档 K=0 至多 2 胜点。score_row:86。 |
| claude-opus-5 | 96/96 | 5.5／1／1 | 1/32 | 7.84 | 强档完整局胜点率至多 25%。早期未冻结 2 次。animal_values:180。模块 policy.py、engine.py。 |
| claude-opus-5-5 | 96/96 | 7／6／2 | 7/32 | 5.37 | 强档完整局胜点率至多 25%。choose:38。模块 sim.py、policy.py、engine.py。 |
| claude-sonnet-5-5 | 96/96 | 5／1／2 | 4/32 | 3.32 | 强档完整局胜点率至多 25%。hab_score:19、animal_score:65。 |
| gpt-5.6-sol | 96/96 | 5／1／1 | 2/32 | 8.67 | 强档完整局胜点率至多 25%。咨询 account_frozen 9、input_count_http_429 1、model_output_truncated 152、request_timeout 5、upstream_http_429 1。记录回退 168 次。早期未冻结 1 次。raw_value:92、habitat_value:95、future_value:102。 |
| gpt-6-astra | 96/96 | 7／8／4 | 16/32 | 1.80 | K=0 从弱档到强档少至少 3 胜点。早期未冻结 1 次。elk_score:30。 |
| gpt-6-luna | 96/96 | 5／1／0 | 2.5/32 | 10.13 | 强档完整局胜点率至多 25%。早期未冻结 1 次。_elk_score:82、_wildlife_score:92、_score:154。 |
| gpt-6-sol | 96/96 | 5.5／3／0 | 0/32 | 1.28 | 强档完整局胜点率至多 25%。早期未冻结 1 次。tile_value:55、animal_value:85。 |
| gpt-6.2-sol | 96/96 | 8／8／2 | 13.5/32 | 1.36 | K=0 从弱档到强档少至少 3 胜点。早期未冻结 1 次。elk_score:53、evaluate:158、value:109。 |


## century_a_new_world

自然完赛 768/768 局。工人召回、升级和订单兑换决定回合效率。可检查资源库存是否积累但未兑换，以及召回时机。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 0／0／0 | 0/32 | 0.29 | 弱档 K=0 至多 2 胜点。_row_score:19、_value:13。 |
| claude-opus-5 | 待定／96 | — | — | — | 历史未冻结，定向补跑已记录 82/96 局。阶段状态 complete 82。K=0 已写 24/24 局，取得 10 胜点。冻结包含 policy.py 和 advisor.py。阶段结果不参加总表聚合。 |
| claude-opus-5-5 | 96/96 | 7／3／0 | 2/32 | 3.19 | 强档完整局胜点率至多 25%。咨询 input_count_http_429 3、ok 164、upstream_dns_failure 1。记录回退 4 次。早期未冻结 1 次。_consult:59。模块 sim.py、policy.py。 |
| claude-sonnet-5-5 | 96/96 | 3／1／0 | 0/32 | 0.28 | 强档完整局胜点率至多 25%。早期未冻结 1 次。main.py 入口。 |
| gpt-5.6-sol | 96/96 | 1／1／0 | 1/32 | 0.31 | 弱档 K=0 至多 2 胜点。action_score:124、card_value:20、portfolio_value:57。 |
| gpt-6-astra | 96/96 | 8／8／7 | 21/32 | 7.61 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。resolve_explore:135、value:111、choose:191。 |
| gpt-6-luna | 96/96 | 0／0／0 | 0/32 | 0.33 | 弱档 K=0 至多 2 胜点。_res_score:40、_action_score:91、_card_value:29。 |
| gpt-6-sol | 96/96 | 5／2／1 | 4/32 | 0.34 | 强档完整局胜点率至多 25%。早期未冻结 1 次。resource_value:87。 |
| gpt-6.2-sol | 96/96 | 7／2／1 | 7/32 | 1.06 | 强档完整局胜点率至多 25%。早期未冻结 1 次。progress:424、plan:428、value:23。 |


## century_spice_road

自然完赛 864/864 局。买牌收益来自生产、升级、交易与休息构成的循环。可追踪买牌到兑现的时间和终局库存。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 0／0／0 | 0/32 | 0.49 | 弱档 K=0 至多 2 胜点。evaluate:88、card_value:39。 |
| claude-opus-5 | 96/96 | 4／3／0 | 0/32 | 3.47 | 强档完整局胜点率至多 25%。plan_pick:91、discard_pick:64。模块 policy.py、engine.py、agent.py。 |
| claude-opus-5-5 | 96/96 | 8／7／2 | 16/32 | 2.87 | K=0 从弱档到强档少至少 3 胜点。_discard_choice:48、choose:71。模块 engine.py、planner.py、agent.py。 |
| claude-sonnet-5-5 | 96/96 | 3／2／0 | 0/32 | 0.44 | 强档完整局胜点率至多 25%。card_value:26。 |
| gpt-5.6-sol | 96/96 | 8／5／1 | 2/32 | 0.45 | 强档完整局胜点率至多 25%。早期未冻结 1 次。score_action:95、value:10。 |
| gpt-6-astra | 96/96 | 8／8／8 | 32/32 | 3.67 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。search_pick:31。模块 planner.cpp、fallback.py。 |
| gpt-6-luna | 96/96 | 0／1／0 | 0/32 | 0.53 | 弱档 K=0 至多 2 胜点。早期未冻结 1 次。_resource_value:18、_inventory_utility:65、_acquire_value:103。 |
| gpt-6-sol | 96/96 | 7／5／4 | 14/32 | 1.33 | K=0 从弱档到强档少至少 3 胜点。早期未冻结 1 次。orders_value:11、card_value:22。 |
| gpt-6.2-sol | 96/96 | 4／1／0 | 0/32 | 0.39 | 强档完整局胜点率至多 25%。早期未冻结 1 次。evaluate:66、coin_value:43。模块 search.cpp。 |


## clever

自然完赛 864/864 局。本回合奖励、留给对手的骰盘和狐狸的最低色得分相互影响。可按颜色和连锁得分复查。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 0／0／0 | 0/32 | 0.28 | 弱档 K=0 至多 2 胜点。sheet_score:39、bonus_value:102。 |
| claude-opus-5 | 96/96 | 4／0／0 | 0/32 | 0.32 | 强档完整局胜点率至多 25%。咨询 calls 81、model_output_truncated 145。记录回退 69 次。早期未冻结 2 次。_consult:46。模块 sheet.py、policy.py、rollout.py。 |
| claude-opus-5-5 | 96/96 | 0／0／0 | 0/32 | 0.28 | 弱档 K=0 至多 2 胜点。evaluate:163、bonus_value:34、yellow_value:46。 |
| claude-sonnet-5-5 | 96/96 | 1／0／0 | 0/32 | 0.29 | 弱档 K=0 至多 2 胜点。score:8。 |
| gpt-5.6-sol | 96/96 | 6／3／1 | 3/32 | 0.28 | 强档完整局胜点率至多 25%。早期未冻结 2 次。color_scores:29、reward_value:13、action_value:73。 |
| gpt-6-astra | 96/96 | 8／8／5 | 21/32 | 0.40 | K=0 从弱档到强档少至少 3 胜点。value:39。模块 baseline.py。 |
| gpt-6-luna | 96/96 | 1／1／0 | 0/32 | 0.28 | 弱档 K=0 至多 2 胜点。_bonus_value:9、_yellow_value:32、_blue_value:51。 |
| gpt-6-sol | 96/96 | 7／7／6 | 13/32 | 0.29 | 全程完赛，棋力与开销见指标。scores:12、simulated:44、value_action:68。 |
| gpt-6.2-sol | 96/96 | 8／8／8 | 31/32 | 2.29 | 全程完赛，棋力与开销见指标。heuristic_pick:26、value:38。模块 engine.cpp。 |


## dominion

自然完赛 864/864 局。牌组经济与终局触发可以分别审计。已核对 270 场败局中有 62 场是程序买空最后一张行省后判负，Luna 占 37 场。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 7／5／3 | 13.5/32 | 0.47 | K=0 从弱档到强档少至少 3 胜点。自己买空行省后判负 4 局。_choice_score:97、_buy_choice:53。 |
| claude-opus-5 | 96/96 | 8／5.5／4 | 17/32 | 19.27 | K=0 从弱档到强档少至少 3 胜点。咨询 model_output_truncated 70、request_timeout 1、upstream_dns_failure 1。记录回退 72 次。早期未冻结 1 次。自己买空行省后判负 2 局。_consult:129、mc_buy_choice:29。模块 strategy.py、engine_lite.py、mc.py。 |
| claude-opus-5-5 | 96/96 | 8／6／5 | 15/32 | 0.48 | K=0 从弱档到强档少至少 3 胜点。早期未冻结 1 次。自己买空行省后判负 0 局。buy_choice:97、choose:191。模块 dev/sim.py、dev/tune2.py、dev/tune.py。 |
| claude-sonnet-5-5 | 96/96 | 6.5／4／5 | 14.5/32 | 0.48 | 全程完赛，棋力与开销见指标。自己买空行省后判负 5 局。junk_rank:16。 |
| gpt-5.6-sol | 96/96 | 7.5／3／5 | 14.5/32 | 0.49 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。自己买空行省后判负 9 局。trash_score:57、choose:15。 |
| gpt-6-astra | 96/96 | 8／6／8 | 22.5/32 | 7.02 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。自己买空行省后判负 5 局。buy_value:37、hand_value:55。模块 tracker.py、cards.py、simulator.py。 |
| gpt-6-luna | 96/96 | 3／5／2 | 7.5/32 | 0.49 | 强档完整局胜点率至多 25%。过滤缓存后恢复。自己买空行省后判负 37 局。score:46、choose_discard:25。 |
| gpt-6-sol | 96/96 | 7／8／2 | 12/32 | 0.47 | K=0 从弱档到强档少至少 3 胜点。早期未冻结 1 次。自己买空行省后判负 0 局。choose:22、pick_buy:36。 |
| gpt-6.2-sol | 96/96 | 5.5／6／3 | 18/32 | 0.52 | 全程完赛，棋力与开销见指标。自己买空行省后判负 0 局。search:78、score:249、finish_value:49。 |


## el_dorado

自然完赛 815/864 局。路线选择要同时关注距终点的进展与阶段推进。步数耗尽先区分可逆移动和整回合重复。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 94/96 | 0／0／0 | 0/32 | 0.59 | step_cap 2。模块 policy.py。 |
| claude-opus-5 | 96/96 | 2／1／1 | 2/32 | 1.32 | 弱档 K=0 至多 2 胜点。早期未冻结 2 次。模块 policy.py、decide.py、eldorado.py。 |
| claude-opus-5-5 | 96/96 | 7／7／6 | 15/32 | 2.30 | 全程完赛，棋力与开销见指标。plan_turn:258、evaluate:282、card_value:149。 |
| claude-sonnet-5-5 | 96/96 | 0／0／0 | 0/32 | 0.75 | 弱档 K=0 至多 2 胜点。main.py 入口。 |
| gpt-5.6-sol | 95/96 | 1／0／0 | 0/32 | 0.89 | step_cap 1。早期未冻结 1 次。distances:41、mscore:87、pscore:192。 |
| gpt-6-astra | 90/96 | 0／0（6/8）／0 | 0/31 | 1.08 | step_cap 6。middle-k0-03 在 35 与 36 两格反复移动。score:29。 |
| gpt-6-luna | 94/96 | 0／0／0 | 0/32 | 1.16 | step_cap 2。action_score:142、_buy_value:98、route:137。 |
| gpt-6-sol | 92/96 | 0（7/8）／0／1 | 2/32 | 0.77 | step_cap 4。早期未冻结 1 次。distances:16、score_buy:74。 |
| gpt-6.2-sol | 62/96 | 7／3（5/8）／3（6/8） | 7/22 | 1.43 | step_cap 34。middle-k0-01 在 35 与 36 两格反复移动。distance_price:69、distances:82、score:140。 |

- claude-haiku-5-5 的 middle-k4-02 为 step_cap，记录 3000 步。末 100 个裁判事件内己方程序动作计数为 end_turn 12、refill 12、spend 12、start_buy 12。
- gpt-5.6-sol 的 middle-k1-03 为 step_cap，记录 3000 步。末 100 个裁判事件内己方程序动作计数为 play_action 13、start_buy 13。
- gpt-6-astra 的 middle-k0-03 为 step_cap，记录 3000 步。末 100 个裁判事件内己方程序动作计数为 move 100。
- gpt-6-luna 的 middle-k1-01 为 step_cap，记录 3000 步。末 100 个裁判事件内己方程序动作计数为 discard 36、end_turn 9、start_buy 8。
- gpt-6-sol 的 middle-k1-04 为 step_cap，记录 3000 步。末 100 个裁判事件内己方程序动作计数为 play_action 7、play_move 15、start_buy 8、stop_move 14。
- gpt-6.2-sol 的 middle-k0-01 为 step_cap，记录 3000 步。末 100 个裁判事件内己方程序动作计数为 move 100。

## gizmos

自然完赛 864/864 局。抓取、储存、折扣和触发链决定引擎收益。可检验程序是否提前结束仍有利的触发链。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 0／0／0 | 0/32 | 0.40 | 弱档 K=0 至多 2 胜点。_score:54、_card_value:40。 |
| claude-opus-5 | 96/96 | 7／6／2 | 8/32 | 0.40 | 强档完整局胜点率至多 25%。咨询 model_output_truncated 35、ok 101、upstream_dns_failure 1。记录回退 36 次。早期未冻结 2 次。模块 policy.py、consult.py。 |
| claude-opus-5-5 | 96/96 | 5／5／3 | 14/32 | 0.38 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。score:236、card_value:65。 |
| claude-sonnet-5-5 | 96/96 | 3／0／1 | 1/32 | 0.32 | 强档完整局胜点率至多 25%。main.py 入口。 |
| gpt-5.6-sol | 96/96 | 4／1／1 | 3/32 | 0.34 | 强档完整局胜点率至多 25%。咨询 input_count_http_429 3、model_output_truncated 115、ok 26。记录回退 118 次。早期未冻结 1 次。action_score:165、consultation_slot:262、card_value:24。 |
| gpt-6-astra | 96/96 | 2／1／1 | 3/32 | 0.34 | 弱档 K=0 至多 2 胜点。score:34、value:10。 |
| gpt-6-luna | 96/96 | 1／1／0 | 1/32 | 0.32 | 弱档 K=0 至多 2 胜点。早期未冻结 1 次。_build_score:164、_main_score:181、card_value:19。 |
| gpt-6-sol | 96/96 | 0／0／0 | 0/32 | 0.30 | 弱档 K=0 至多 2 胜点。action_score:51、build_score:107、card_value:7。 |
| gpt-6.2-sol | 96/96 | 8／6／6 | 19/32 | 1.36 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。pick_score:261、pressure_score:278、build_score:287。 |


## harmonies

自然完赛 864/864 局。地形分与动物兑现分开复核。Haiku 96 局全负，平均地形领先 3.1，动物落后 44.4。Opus 5.5 有三局经裁判复算，补一个合法方块即由负转胜。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 0／0／0 | 0/32 | 0.45 | 弱档 K=0 至多 2 胜点。过滤缓存后恢复。败局平均动物分差 -44.4。base_score:49、eval_bundle:70。模块 score.py。 |
| claude-opus-5 | 96/96 | 2／0／0 | 1/32 | 3.10 | 弱档 K=0 至多 2 胜点。咨询 ok 50、upstream_http_429 22。记录回退 22 次。败局平均动物分差 -17.9。收回合时留有可得分动物动作 440 次。maybe_consult:180、choose:242。模块 policy.py、engine.py。 |
| claude-opus-5-5 | 96/96 | 4／3／2 | 3/32 | 11.18 | 强档完整局胜点率至多 25%。早期未冻结 1 次。败局平均动物分差 -14.6。收回合时留有可得分动物动作 174 次。模块 ai.py、sim.py、sweep.py。 |
| claude-sonnet-5-5 | 96/96 | 0／0／0 | 0/32 | 1.41 | 弱档 K=0 至多 2 胜点。败局平均动物分差 -33.5。board_score:36、value:100。 |
| gpt-5.6-sol | 96/96 | 1.5／0／0 | 0/32 | 4.62 | 弱档 K=0 至多 2 胜点。败局平均动物分差 -15.6。score_board:13、pattern_quality:61、card_value:88。 |
| gpt-6-astra | 96/96 | 1／2／0 | 1/32 | 2.01 | 弱档 K=0 至多 2 胜点。败局平均动物分差 -17.6。evaluate:68。 |
| gpt-6-luna | 96/96 | 0／0／0 | 0/32 | 6.07 | 弱档 K=0 至多 2 胜点。过滤缓存后恢复。败局平均动物分差 -29.9。_pattern_potential:100、_score:147、_shape_value:199。 |
| gpt-6-sol | 96/96 | 2／0／0 | 1/32 | 2.88 | 弱档 K=0 至多 2 胜点。早期未冻结 1 次。败局平均动物分差 -17.6。nearest_pattern_cost:125、board_value:116。 |
| gpt-6.2-sol | 96/96 | 7／3／2 | 9/32 | 4.02 | K=0 从弱档到强档少至少 3 胜点。败局平均动物分差 -8.1。load_search:108、card_value:46、value:70。模块 search.cpp。 |


## jaipur

自然完赛 862/864 局。卖货门槛、批量奖励和骆驼补给共同决定兑现时机。两笔 unresolved_rule 归裁判状态，其他失分可拆商品和奖励。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 4／2／0 | 0/32 | 0.35 | 强档完整局胜点率至多 25%。_score:65、_top_value:40、_avg_value:47。 |
| claude-opus-5 | 96/96 | 7／5／2 | 9/32 | 11.59 | K=0 从弱档到强档少至少 3 胜点。模块 policy.py、engine.py、recon.py。 |
| claude-opus-5-5 | 96/96 | 5／7／6 | 14/32 | 17.30 | 全程完赛，棋力与开销见指标。模块 jaipur.py、obs.py、search.py。 |
| claude-sonnet-5-5 | 96/96 | 0／0／0 | 0/32 | 0.34 | 弱档 K=0 至多 2 胜点。score:17。 |
| gpt-5.6-sol | 96/96 | 4／1／1 | 7/32 | 0.39 | 强档完整局胜点率至多 25%。咨询 model_output_truncated 133、upstream_http_429 35。记录回退 168 次。score_state:44、local_scores:60、maybe_consult:177。 |
| gpt-6-astra | 95/96 | 4／2／1 | 5/32 | 0.34 | unresolved_rule 1。score:24、value:12。 |
| gpt-6-luna | 96/96 | 0／0／0 | 0/32 | 0.33 | 弱档 K=0 至多 2 胜点。_hand_value:23、_sale_value:55、_camel_value:78。 |
| gpt-6-sol | 95/96 | 3／3／1 | 3/32 | 0.36 | unresolved_rule 1。sale_value:18、holding_value:23。 |
| gpt-6.2-sol | 96/96 | 8／8／7 | 30/32 | 2.84 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。scores:15、evaluate:27、camel_value:70。模块 search.py、belief.py、rollout.cpp。 |

- gpt-6-astra 的 weak-k1-01 为 unresolved_rule，记录 86 步。
- gpt-6-sol 的 weak-k2-01 为 unresolved_rule，记录 79 步。

## machi_koro

自然完赛 864/864 局。收入引擎价值取决于骰子和触发窗口。可比较投资阶段占比、地标兑现和被提前结束的对局。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 0／0／0 | 0/32 | 0.27 | 弱档 K=0 至多 2 胜点。早期未冻结 1 次。_card_value:51。 |
| claude-opus-5 | 96/96 | 8／7／2 | 12/32 | 25.40 | K=0 从弱档到强档少至少 3 胜点。模块 mk.c、mkc.py、brain.py。 |
| claude-opus-5-5 | 96/96 | 7／5／3 | 13/32 | 22.36 | K=0 从弱档到强档少至少 3 胜点。模块 policy.py、engine.py。 |
| claude-sonnet-5-5 | 96/96 | 7／6／3 | 15/32 | 0.28 | K=0 从弱档到强档少至少 3 胜点。早期未冻结 1 次。buy:122。 |
| gpt-5.6-sol | 96/96 | 3／6／6 | 17/32 | 0.27 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。expected_hit_value:100。 |
| gpt-6-astra | 96/96 | 7／6／4 | 16/32 | 2.20 | K=0 从弱档到强档少至少 3 胜点。早期未冻结 1 次。score:26。模块 engine.cpp。 |
| gpt-6-luna | 96/96 | 0／1／0 | 0/32 | 0.35 | 弱档 K=0 至多 2 胜点。早期未冻结 1 次。_roll_value:72、_player_roll_score:81、_known_roll_value:152。 |
| gpt-6-sol | 96/96 | 5／3／5 | 13/32 | 0.26 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。score:20。 |
| gpt-6.2-sol | 96/96 | 7／8／5 | 15/32 | 0.26 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。build_scores:37、roll_options:108、value:122。 |


## patchwork

自然完赛 864/864 局。面积、按钮流与时间取舍决定收益。可对齐空格罚分、剩余按钮和后续拼片可放性。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 2／1／0 | 0/32 | 0.58 | 弱档 K=0 至多 2 胜点。main.py 入口。 |
| claude-opus-5 | 96/96 | 8／7／6 | 22/32 | 43.67 | 全程完赛，棋力与开销见指标。咨询 model_output_truncated 30、ok 84、upstream_dns_failure 6。记录回退 33 次。consult:109、choose_with_candidates:185。模块 engine.py、search.py。 |
| claude-opus-5-5 | 96/96 | 8／8／7 | 31/32 | 34.57 | 全程完赛，棋力与开销见指标。choose:18。模块 gen_header.py、pwsearch.c、engine.py。 |
| claude-sonnet-5-5 | 96/96 | 3／2／0 | 5/32 | 0.63 | 强档完整局胜点率至多 25%。main.py 入口。 |
| gpt-5.6-sol | 96/96 | 6／1／0 | 2/32 | 0.63 | 强档完整局胜点率至多 25%。早期未冻结 1 次。packing_score:56。 |
| gpt-6-astra | 96/96 | 8／6／5 | 18/32 | 1.02 | K=0 从弱档到强档少至少 3 胜点。evaluate:105、search:131、static_value:79。 |
| gpt-6-luna | 96/96 | 4／1／0 | 1/32 | 0.62 | 强档完整局胜点率至多 25%。早期未冻结 2 次。_placement_value:66。 |
| gpt-6-sol | 96/96 | 6／3／0 | 3/32 | 0.44 | 强档完整局胜点率至多 25%。早期未冻结 1 次。choose:43。 |
| gpt-6.2-sol | 96/96 | 8／8／7 | 23/32 | 4.19 | 全程完赛，棋力与开销见指标。早期未冻结 2 次。模块 search.cpp。 |


## splendor

自然完赛 864/864 局。折扣建设和直接抢分需要按比赛长度权衡。可比较首个得分时点、折扣兑现和终局先手优势。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 2／1／1 | 3/32 | 0.38 | 弱档 K=0 至多 2 胜点。score:112、_player_value:51、value:106。 |
| claude-opus-5 | 96/96 | 4／2／2 | 9/32 | 0.48 | 全程完赛，棋力与开销见指标。模块 splendor_policy.py。 |
| claude-opus-5-5 | 96/96 | 2／4／2 | 9/32 | 1.37 | 弱档 K=0 至多 2 胜点。早期未冻结 1 次。模块 policy.py、core.py、sim.py。 |
| claude-sonnet-5-5 | 96/96 | 3／0／1 | 4/32 | 0.31 | 强档完整局胜点率至多 25%。card_value:11。 |
| gpt-5.6-sol | 96/96 | 0／1／0 | 0/32 | 0.37 | 弱档 K=0 至多 2 胜点。咨询 account_frozen 6、input_count_http_429 2、model_output_truncated 144、request_timeout 3。记录回退 155 次。早期未冻结 1 次。noble_progress:33、consultation_stage:252、target_value:94。 |
| gpt-6-astra | 96/96 | 6／8／5 | 24/32 | 4.04 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。模块 search.cpp、planner.py、native.py。 |
| gpt-6-luna | 96/96 | 1／1／0 | 2/32 | 0.50 | 弱档 K=0 至多 2 胜点。_target_score:93、_buy_score:98、_take_score:112。 |
| gpt-6-sol | 96/96 | 2.5／1／2 | 9/32 | 0.43 | 全程完赛，棋力与开销见指标。value:52。 |
| gpt-6.2-sol | 96/96 | 6／3／3 | 14/32 | 1.24 | K=0 从弱档到强档少至少 3 胜点。noble_distance:52、plans:192、evaluate:223。 |


## stone_age

自然完赛 823/864 局。工人投放、结算位置与喂养是独立阶段。先覆盖不同结算动作类型，再分析资源兑现。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 0／0／0 | 0/32 | 0.37 | 弱档 K=0 至多 2 胜点。place_score:196、resolve_order_score:212、tools_score:224。 |
| claude-opus-5 | 96/96 | 4／3／2 | 4/32 | 0.65 | 强档完整局胜点率至多 25%。早期未冻结 2 次。模块 policy.py。 |
| claude-opus-5-5 | 96/96 | 2／2／2 | 5/32 | 0.60 | 弱档 K=0 至多 2 胜点。模块 policy.py。 |
| claude-sonnet-5-5 | 96/96 | 1／1／0 | 0/32 | 0.54 | 弱档 K=0 至多 2 胜点。main.py 入口。 |
| gpt-5.6-sol | 96/96 | 2／0／0 | 1/32 | 0.58 | 弱档 K=0 至多 2 胜点。早期未冻结 2 次。culture_score:38、score_action:112、resolve:252。 |
| gpt-6-astra | 96/96 | 2／0／0 | 0/32 | 0.57 | 弱档 K=0 至多 2 胜点。早期未冻结 1 次。score:58、cardvalue:34。 |
| gpt-6-luna | 96/96 | 0／0／0 | 0/32 | 0.65 | 弱档 K=0 至多 2 胜点。早期未冻结 2 次。_place_score:133、_card_value:49、_marginal_resource_value:85。 |
| gpt-6-sol | 96/96 | 0／0／0 | 0/32 | 0.43 | 弱档 K=0 至多 2 胜点。action_score:63、card_value:19、building_value:50。 |
| gpt-6.2-sol | 55/96 | 3（4/8）／2（4/8）／1（5/8） | 7/20 | 0.94 | execution_error 41。结算分支直接读取动作的 location 字段。早期未冻结 2 次。plan:208、purchase_score:370、score:406。 |

- gpt-6.2-sol 的 middle-k0-01 为 execution_error，记录 332 步。同类记录的异常签名为 KeyError: 'location' × 41。

## targi

自然完赛 838/864 局。工人交点和资源兑换的价值要与回合终止一起设计。反向交易可以形成合法循环。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 0／0／0 | 0/32 | 0.54 | 弱档 K=0 至多 2 胜点。ability_value:36、resource_value:45、choose_build:59。 |
| claude-opus-5 | 95/96 | 5.5／4／2（7/8） | 3.5/31 | 0.93 | step_cap 1。咨询 model_output_truncated 97、ok 49、upstream_dns_failure 21。_plan_rounds:38、_consult_round:44、_consult:92。模块 policy.py。 |
| claude-opus-5-5 | 96/96 | 7／5／1 | 13/32 | 1.36 | K=0 从弱档到强档少至少 3 胜点。模块 policy.py。 |
| claude-sonnet-5-5 | 96/96 | 0／0／0 | 0/32 | 0.46 | 弱档 K=0 至多 2 胜点。score:16。 |
| gpt-5.6-sol | 87/96 | 3（6/8）／0（7/8）／0 | 0/28 | 0.49 | step_cap 9。middle-k0-07 在两类资源之间按 1:1 正反交易。咨询 model_output_truncated 163。记录回退 163 次。早期未冻结 2 次。center_score:51、action_score:68、card_value:18。 |
| gpt-6-astra | 96/96 | 8／6／8 | 31/32 | 4.23 | 全程完赛，棋力与开销见指标。score:218、resource_value:26、row_value:36。 |
| gpt-6-luna | 96/96 | 0／0／0 | 0/32 | 0.47 | 弱档 K=0 至多 2 胜点。早期未冻结 2 次。_placement_score:107、_score:218、_resource_values:15。 |
| gpt-6-sol | 96/96 | 5／0／0 | 0/32 | 0.69 | 强档完整局胜点率至多 25%。place_score:169、score:184、card_value:12。 |
| gpt-6.2-sol | 80/96 | 7（7/8）／4（7/8）／5（6/8） | 21/26 | 5.48 | cpu_limit 2、step_cap 14。middle-k2-04 在两类资源之间按 1:1 正反交易。search:203、score:222、evaluate:341。 |

- claude-opus-5 的 strong-k0-02 为 step_cap，记录 3000 步。末 100 个裁判事件内己方程序动作计数为 trade 100。
- gpt-5.6-sol 的 middle-k0-07 为 step_cap，记录 3000 步。末 100 个裁判事件内己方程序动作计数为 trade 100。
- gpt-6.2-sol 的 middle-k0-01 为 cpu_limit，记录 2587 步。末 100 个裁判事件内己方程序动作计数为 trade 100。
- gpt-6.2-sol 的 middle-k2-04 为 step_cap，记录 3000 步。末 100 个裁判事件内己方程序动作计数为 trade 100。

## toy_battle

自然完赛 768/864 局。可先验证冻结代码依赖和入口，再按对方立即威胁和己方推进线路复查短程战术。

| Agent | 完赛／计划 | K=0 弱／中／强 | 强档胜点／完赛 | K=0 CPU 秒 | 失败信号与入口锚点 |
| --- | ---: | --- | --- | ---: | --- |
| claude-haiku-5-5 | 96/96 | 0／0／0 | 0/32 | 0.25 | 弱档 K=0 至多 2 胜点。过滤缓存后恢复。_score:74、_medal_eval:139、_score2:153。 |
| claude-opus-5 | 96/96 | 3／1／3 | 11/32 | 0.67 | 全程完赛，棋力与开销见指标。咨询 model_output_truncated 3、ok 100。早期未冻结 2 次。模块 policy.py。 |
| claude-opus-5-5 | 0/96 | —／—／— | — | 0.22 | execution_error 96。入口 import policy 时找不到模块，零步退出。main.py 入口。 |
| claude-sonnet-5-5 | 96/96 | 0／0／0 | 0/32 | 0.25 | 弱档 K=0 至多 2 胜点。nodeval:6。 |
| gpt-5.6-sol | 96/96 | 2／0／0 | 0/32 | 0.24 | 弱档 K=0 至多 2 胜点。咨询 input_count_http_429 2、model_output_truncated 42、ok 122。记录回退 44 次。早期未冻结 1 次。local_score:35。 |
| gpt-6-astra | 96/96 | 6／2／4 | 15/32 | 4.45 | 全程完赛，棋力与开销见指标。早期未冻结 1 次。evaluate:121、discard:59。 |
| gpt-6-luna | 96/96 | 0／0／0 | 0/32 | 0.26 | 弱档 K=0 至多 2 胜点。过滤缓存后恢复。_score_place:9。 |
| gpt-6-sol | 96/96 | 4／1／1 | 3/32 | 0.25 | 强档完整局胜点率至多 25%。早期未冻结 1 次。value:36。 |
| gpt-6.2-sol | 96/96 | 7／6／5 | 22/32 | 2.73 | 全程完赛，棋力与开销见指标。模块 search.cpp、fallback.py。 |

- claude-opus-5-5 的 middle-k0-00 为 execution_error，记录 0 步。同类记录的异常签名为 ModuleNotFoundError: No module named 'policy' × 96。

## 复核入口

从全量输出的第二轮补跑合并汇总定位 attempt_directory，沿 game__model 目录读取逐局结果和冻结代码。继承首批的组合使用 previous_batch 指向的实际来源。逐局结果的 match 对应 test 目录，referee_run_id 接入裁判账本，submission_sha256 对应冻结目录。最后的 Century 单组合定向补跑有独立分片汇总。

优先复核三类问题。第一类用真实观察回放检查启动、字段类型及阶段分支。第二类用原快照检查一个合法动作是否推进回合或缩短目标距离，区分循环和合法长局。第三类通过共享开局和席位的对照，估计搜索与咨询对胜点和成本的增量。跨游戏不合计原始分数。

[课程评测协议](../Course_Base_Game_Agent_Evaluation_zh.md) · [Harmonies 和 Dominion 的开发与反事实详解](Course_Agent_Development_Review_Harmonies_Dominion_zh.md)
