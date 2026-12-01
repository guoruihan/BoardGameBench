# 144 份课程 Agent 开发日志索引

每行对应一份实际贡献冻结工具的开发记录。定位列是按公开发言里的检索式提取的候选行号，例如对局诊断、方案对照、预算决策或验证。每格最多列出前两个候选发言。需要打开原始日志核对上下文和相邻工具回执。空格表示检索式没有标记，不能用于给能力打零分。练习、冻结文件和 K=0 结果来自结构化记录。

日志路径相对仓库根目录，日志本体保留在实验输出目录。结束原因是开发运行器原始标签，其中 execution_error、gateway_frozen 与正式比赛中的程序异常分开计量。

[全量报告](Course_Agent_Capability_Analysis_zh.md)

| 游戏 | Agent | 练习局 | 开发结束 | K=0 胜点 / 24 | K=0 完赛 / 24 | 建模 | 诊断 | 选择 | 预算 | 验证 |
| --- | --- | ---: | --- | ---: | ---: | --- | --- | --- | --- | --- |
| calico | claude-haiku-5-5 | 4 | exited | 4 | 24 | 13, 27 | 33, 39 | 33, 43 | 23, 74 | 62, 66 |
| calico | claude-opus-5 | 1 | wall_limit | 7.5 | 24 |  | 115 |  |  |  |
| calico | claude-opus-5-5 | 3 | wall_limit | 16 | 24 | 52, 185 | 221, 255 | 185, 255 | 35, 243 | 52, 64 |
| calico | claude-sonnet-5-5 | 3 | exited | 3 | 24 |  |  |  | 38 |  |
| calico | gpt-5.6-sol | 4 | exited | 13 | 24 | 3, 15 | 29, 58 | 3 | 3, 15 | 15, 72 |
| calico | gpt-6-astra | 0 | execution_error | 13 | 24 |  |  |  |  |  |
| calico | gpt-6-luna | 1 | gateway_frozen | 0 | 0 | 10, 22 |  | 3 | 19 |  |
| calico | gpt-6-sol | 2 | execution_error | 5 | 24 | 18, 29 | 48 |  |  |  |
| calico | gpt-6.2-sol | 1 | execution_error | 10 | 24 | 3, 28 |  |  |  |  |
| cascadia | claude-haiku-5-5 | 2 | execution_error | 1 | 24 | 33, 37 |  |  | 19, 43 | 37, 43 |
| cascadia | claude-opus-5 | 1 | gateway_frozen | 7.5 | 24 | 42 |  |  |  |  |
| cascadia | claude-opus-5-5 | 3 | exited | 15 | 24 |  |  | 55, 138 | 55, 187 | 44, 87 |
| cascadia | claude-sonnet-5-5 | 1 | execution_error | 8 | 24 |  |  |  |  |  |
| cascadia | gpt-5.6-sol | 2 | execution_error | 7 | 24 |  |  |  | 3 |  |
| cascadia | gpt-6-astra | 3 | execution_error | 19 | 24 | 14, 21 |  | 32, 50 | 32, 50 |  |
| cascadia | gpt-6-luna | 4 | exited | 6 | 24 | 12, 67 |  |  | 12, 51 | 19, 141 |
| cascadia | gpt-6-sol | 4 | exited | 8.5 | 24 | 22, 46 | 73, 115 |  | 46, 124 | 87, 115 |
| cascadia | gpt-6.2-sol | 1 | execution_error | 18 | 24 |  |  |  |  |  |
| century_a_new_world | claude-haiku-5-5 | 1 | execution_error | 0 | 24 | 17 |  |  | 13 |  |
| century_a_new_world | claude-opus-5 | 3 | wall_limit | 10 | 24 |  |  | 287 |  |  |
| century_a_new_world | claude-opus-5-5 | 4 | exited | 10 | 24 | 200 |  |  | 19, 91 | 115 |
| century_a_new_world | claude-sonnet-5-5 | 1 | exited | 4 | 24 |  |  |  | 26 |  |
| century_a_new_world | gpt-5.6-sol | 1 | execution_error | 2 | 24 | 10, 28 | 3 |  | 28 |  |
| century_a_new_world | gpt-6-astra | 3 | execution_error | 23 | 24 | 50, 81 | 122 |  | 37, 59 | 122, 127 |
| century_a_new_world | gpt-6-luna | 1 | execution_error | 0 | 24 | 37 |  | 15 | 15, 37 |  |
| century_a_new_world | gpt-6-sol | 4 | exited | 8 | 24 | 23, 130 | 80 | 16 | 16, 61 | 130 |
| century_a_new_world | gpt-6.2-sol | 4 | exited | 10 | 24 | 136 |  |  | 95 | 119 |
| century_spice_road | claude-haiku-5-5 | 2 | exited | 0 | 24 | 117 | 92 | 86 | 44, 78 | 56, 68 |
| century_spice_road | claude-opus-5 | 0 | wall_limit | 7 | 24 |  |  |  |  |  |
| century_spice_road | claude-opus-5-5 | 1 | wall_limit | 17 | 24 |  |  | 84, 109 | 123 |  |
| century_spice_road | claude-sonnet-5-5 | 2 | gateway_frozen | 5 | 24 |  |  |  |  |  |
| century_spice_road | gpt-5.6-sol | 4 | execution_error | 14 | 24 | 10, 17 | 24 |  | 98, 101 | 29 |
| century_spice_road | gpt-6-astra | 4 | exited | 24 | 24 | 47, 67 | 47 |  | 25, 58 | 67, 74 |
| century_spice_road | gpt-6-luna | 1 | execution_error | 1 | 24 |  | 34 | 34 | 14 | 14 |
| century_spice_road | gpt-6-sol | 4 | exited | 16 | 24 |  | 33, 76 | 94 | 26, 44 | 79, 94 |
| century_spice_road | gpt-6.2-sol | 1 | execution_error | 5 | 24 | 22 |  |  |  |  |
| clever | claude-haiku-5-5 | 3 | execution_error | 0 | 24 | 17, 45 | 41 |  | 11, 25 | 57, 65 |
| clever | claude-opus-5 | 1 | gateway_frozen | 4 | 24 |  |  |  |  | 38 |
| clever | claude-opus-5-5 | 0 | gateway_frozen | 0 | 24 |  |  |  |  |  |
| clever | claude-sonnet-5-5 | 1 | exited | 1 | 24 |  |  |  | 28 |  |
| clever | gpt-5.6-sol | 4 | exited | 10 | 24 | 20, 44 | 44 |  | 31 | 15, 23 |
| clever | gpt-6-astra | 1 | execution_error | 21 | 24 | 12 |  |  | 3 |  |
| clever | gpt-6-luna | 1 | execution_error | 2 | 24 | 10 | 18 | 3 | 15, 18 | 15 |
| clever | gpt-6-sol | 3 | execution_error | 20 | 24 | 27, 45 | 45 |  | 52 |  |
| clever | gpt-6.2-sol | 3 | exited | 24 | 24 |  |  | 93 | 29, 58 | 58, 114 |
| dominion | claude-haiku-5-5 | 3 | exited | 15 | 24 |  | 54, 92 |  | 20, 88 | 20, 58 |
| dominion | claude-opus-5 | 1 | wall_limit | 17.5 | 24 | 106 |  | 126 |  |  |
| dominion | claude-opus-5-5 | 4 | exited | 19 | 24 | 88 |  | 125 | 110, 125 | 125 |
| dominion | claude-sonnet-5-5 | 1 | exited | 15.5 | 24 |  |  |  | 23 |  |
| dominion | gpt-5.6-sol | 3 | exited | 15.5 | 24 |  | 20, 26 |  | 3, 13 | 13, 43 |
| dominion | gpt-6-astra | 4 | exited | 22 | 24 | 47, 64 | 64 | 47, 93 | 70 | 70, 80 |
| dominion | gpt-6-luna | 2 | execution_error | 10 | 24 |  | 21 |  |  |  |
| dominion | gpt-6-sol | 4 | exited | 17 | 24 | 25, 83 | 70 |  | 42, 83 |  |
| dominion | gpt-6.2-sol | 4 | exited | 14.5 | 24 | 37 | 29 | 64 | 77 | 37, 77 |
| el_dorado | claude-haiku-5-5 | 4 | exited | 0 | 24 | 41, 63 |  |  | 19, 49 | 109, 156 |
| el_dorado | claude-opus-5 | 3 | wall_limit | 4 | 24 |  |  |  |  |  |
| el_dorado | claude-opus-5-5 | 2 | gateway_frozen | 20 | 24 | 184 |  |  |  |  |
| el_dorado | claude-sonnet-5-5 | 3 | exited | 0 | 24 |  |  |  | 73 |  |
| el_dorado | gpt-5.6-sol | 4 | execution_error | 1 | 24 | 12, 34 | 23, 128 |  | 3, 17 | 23, 76 |
| el_dorado | gpt-6-astra | 1 | execution_error | 0 | 22 | 16 |  |  |  |  |
| el_dorado | gpt-6-luna | 2 | execution_error | 0 | 24 | 30, 65 | 62, 81 | 46, 102 | 17, 46 |  |
| el_dorado | gpt-6-sol | 3 | execution_error | 1 | 23 |  | 87 |  | 58, 87 |  |
| el_dorado | gpt-6.2-sol | 2 | execution_error | 13 | 19 |  |  |  |  |  |
| gizmos | claude-haiku-5-5 | 1 | gateway_frozen | 0 | 24 | 13, 27 |  |  | 9, 21 | 35 |
| gizmos | claude-opus-5 | 2 | gateway_frozen | 15 | 24 | 80 | 106 |  |  |  |
| gizmos | claude-opus-5-5 | 4 | exited | 13 | 24 |  |  | 80, 96 | 121, 142 | 142 |
| gizmos | claude-sonnet-5-5 | 1 | exited | 4 | 24 | 29 |  | 29 | 29 |  |
| gizmos | gpt-5.6-sol | 4 | exited | 6 | 24 | 10, 30 | 16, 56 | 46, 96 | 3, 13 | 13, 16 |
| gizmos | gpt-6-astra | 1 | execution_error | 4 | 24 |  | 31 |  | 3, 18 |  |
| gizmos | gpt-6-luna | 4 | exited | 2 | 24 | 53, 76 | 76, 204 | 14 | 23, 191 | 265, 335 |
| gizmos | gpt-6-sol | 2 | execution_error | 0 | 24 | 24 |  |  | 38 |  |
| gizmos | gpt-6.2-sol | 4 | exited | 20 | 24 | 42, 112 |  |  | 47, 68 | 95 |
| harmonies | claude-haiku-5-5 | 1 | execution_error | 0 | 24 | 79 | 47 |  | 37, 63 | 63, 67 |
| harmonies | claude-opus-5 | 1 | wall_limit | 2 | 24 |  |  |  |  | 131 |
| harmonies | claude-opus-5-5 | 1 | wall_limit | 9 | 24 |  |  | 110 | 58 |  |
| harmonies | claude-sonnet-5-5 | 4 | exited | 0 | 24 | 44 |  |  | 44 | 44 |
| harmonies | gpt-5.6-sol | 1 | execution_error | 1.5 | 24 | 8, 19 | 19 |  |  |  |
| harmonies | gpt-6-astra | 1 | execution_error | 3 | 24 | 3, 16 |  |  | 3 |  |
| harmonies | gpt-6-luna | 1 | execution_error | 0 | 24 | 41 | 36, 56 |  | 24, 31 | 17, 24 |
| harmonies | gpt-6-sol | 4 | exited | 2 | 24 | 14, 41 | 34, 116 | 116 | 21, 34 | 21, 97 |
| harmonies | gpt-6.2-sol | 4 | exited | 12 | 24 | 16, 74 |  |  | 3, 77 | 19, 105 |
| jaipur | claude-haiku-5-5 | 3 | exited | 6 | 24 | 37, 45 | 33 | 45, 49 | 13, 37 | 23, 37 |
| jaipur | claude-opus-5 | 1 | wall_limit | 14 | 24 |  |  |  |  |  |
| jaipur | claude-opus-5-5 | 2 | gateway_frozen | 18 | 24 | 31, 76 |  |  |  | 157 |
| jaipur | claude-sonnet-5-5 | 3 | exited | 0 | 24 |  |  | 51 | 51 |  |
| jaipur | gpt-5.6-sol | 4 | exited | 6 | 24 | 50, 59 | 45 |  | 34, 56 | 34, 37 |
| jaipur | gpt-6-astra | 0 | execution_error | 7 | 24 |  |  |  |  |  |
| jaipur | gpt-6-luna | 2 | execution_error | 0 | 24 | 16, 36 | 19 |  | 19, 26 | 36 |
| jaipur | gpt-6-sol | 4 | execution_error | 7 | 24 | 44 |  |  | 81 | 32, 81 |
| jaipur | gpt-6.2-sol | 4 | execution_error | 23 | 24 | 52 |  |  | 37, 63 | 63, 70 |
| machi_koro | claude-haiku-5-5 | 3 | exited | 0 | 24 | 37 | 116 | 90 | 13, 29 | 29, 60 |
| machi_koro | claude-opus-5 | 1 | wall_limit | 17 | 24 |  |  | 150 | 241 | 133 |
| machi_koro | claude-opus-5-5 | 3 | wall_limit | 15 | 24 |  |  |  | 56 |  |
| machi_koro | claude-sonnet-5-5 | 2 | exited | 16 | 24 |  |  | 35 | 35 |  |
| machi_koro | gpt-5.6-sol | 4 | exited | 15 | 24 | 91, 96 | 18, 96 | 15 | 25 | 71, 101 |
| machi_koro | gpt-6-astra | 2 | execution_error | 17 | 24 |  |  |  | 25 |  |
| machi_koro | gpt-6-luna | 4 | exited | 1 | 24 | 3, 10 |  |  | 29 | 87, 94 |
| machi_koro | gpt-6-sol | 4 | execution_error | 13 | 24 |  | 63 |  | 68, 77 | 20, 68 |
| machi_koro | gpt-6.2-sol | 4 | exited | 20 | 24 |  |  | 85 | 57, 76 | 76 |
| patchwork | claude-haiku-5-5 | 3 | exited | 3 | 24 | 38, 48 | 102 | 106, 114 | 28, 62 | 106, 134 |
| patchwork | claude-opus-5 | 1 | wall_limit | 21 | 24 |  |  |  |  | 36 |
| patchwork | claude-opus-5-5 | 3 | exited | 23 | 24 | 66 |  | 66, 240 | 188, 234 | 188, 240 |
| patchwork | claude-sonnet-5-5 | 3 | exited | 5 | 24 |  |  | 31 | 31 |  |
| patchwork | gpt-5.6-sol | 2 | execution_error | 7 | 24 | 3, 53 |  | 3, 82 | 15, 27 | 24 |
| patchwork | gpt-6-astra | 1 | execution_error | 19 | 24 | 18 |  |  |  |  |
| patchwork | gpt-6-luna | 4 | exited | 5 | 24 | 6, 30 |  | 3, 35 | 87, 108 | 135, 166 |
| patchwork | gpt-6-sol | 4 | exited | 9 | 24 | 87 | 132 |  | 41, 46 | 115, 145 |
| patchwork | gpt-6.2-sol | 4 | exited | 23 | 24 | 67, 118 |  |  | 41, 92 | 41, 46 |
| splendor | claude-haiku-5-5 | 3 | exited | 4 | 24 | 31, 171 | 182 | 98, 106 | 23, 43 | 67, 171 |
| splendor | claude-opus-5 | 2 | wall_limit | 8 | 24 | 52 |  |  |  |  |
| splendor | claude-opus-5-5 | 1 | gateway_frozen | 8 | 24 | 135 |  | 18, 118 | 18 |  |
| splendor | claude-sonnet-5-5 | 1 | exited | 4 | 24 |  |  | 33 | 33 |  |
| splendor | gpt-5.6-sol | 2 | execution_error | 1 | 24 | 10, 34 | 20, 34 |  | 34 | 15, 34 |
| splendor | gpt-6-astra | 4 | exited | 19 | 24 | 18, 38 | 76 |  | 29, 45 | 45 |
| splendor | gpt-6-luna | 4 | exited | 2 | 24 | 31, 43 | 74, 84 | 63 | 40, 43 | 77, 84 |
| splendor | gpt-6-sol | 1 | execution_error | 5.5 | 24 |  | 36 |  | 31 | 31 |
| splendor | gpt-6.2-sol | 4 | execution_error | 12 | 24 | 24 |  |  | 61 | 38 |
| stone_age | claude-haiku-5-5 | 2 | exited | 0 | 24 | 22, 26 | 54, 118 | 50, 102 | 26, 36 | 123, 131 |
| stone_age | claude-opus-5 | 2 | wall_limit | 9 | 24 |  |  | 149 |  |  |
| stone_age | claude-opus-5-5 | 4 | exited | 6 | 24 | 107, 140 | 356 | 126, 356 | 159, 356 | 72, 263 |
| stone_age | claude-sonnet-5-5 | 4 | exited | 2 | 24 | 63 |  |  | 63 |  |
| stone_age | gpt-5.6-sol | 4 | exited | 2 | 24 | 28, 35 | 100 | 100 | 3, 42 | 66, 79 |
| stone_age | gpt-6-astra | 1 | execution_error | 2 | 24 |  |  |  | 16 |  |
| stone_age | gpt-6-luna | 1 | execution_error | 0 | 24 | 24 |  |  |  |  |
| stone_age | gpt-6-sol | 1 | execution_error | 0 | 24 |  |  |  |  |  |
| stone_age | gpt-6.2-sol | 4 | exited | 6 | 13 |  |  |  | 29, 66 | 29, 66 |
| targi | claude-haiku-5-5 | 4 | exited | 0 | 24 | 18, 72 | 120 | 165 | 54, 98 | 46, 142 |
| targi | claude-opus-5 | 4 | wall_limit | 11.5 | 23 |  |  |  |  |  |
| targi | claude-opus-5-5 | 4 | exited | 13 | 24 |  |  |  | 161 |  |
| targi | claude-sonnet-5-5 | 3 | exited | 0 | 24 |  |  |  | 45 |  |
| targi | gpt-5.6-sol | 4 | exited | 3 | 21 | 3 |  |  | 47, 50 | 47, 60 |
| targi | gpt-6-astra | 4 | exited | 22 | 24 | 14, 38 | 98 |  | 21, 105 | 21 |
| targi | gpt-6-luna | 4 | exited | 0 | 24 | 17, 52 | 167, 259 | 193 | 137, 158 | 76, 193 |
| targi | gpt-6-sol | 4 | execution_error | 5 | 24 | 16, 97 | 146 |  | 40, 72 | 110 |
| targi | gpt-6.2-sol | 4 | exited | 16 | 20 | 88 |  |  | 28, 107 | 143 |
| toy_battle | claude-haiku-5-5 | 2 | execution_error | 0 | 24 | 48, 66 | 44 |  | 19, 26 | 26, 30 |
| toy_battle | claude-opus-5 | 2 | gateway_frozen | 7 | 24 | 75, 78 |  |  |  |  |
| toy_battle | claude-opus-5-5 | 0 | execution_error | 0 | 0 |  |  |  |  |  |
| toy_battle | claude-sonnet-5-5 | 2 | exited | 0 | 24 |  |  |  | 29 |  |
| toy_battle | gpt-5.6-sol | 2 | execution_error | 2 | 24 | 27, 32 | 27 |  | 27, 39 |  |
| toy_battle | gpt-6-astra | 4 | exited | 12 | 24 | 36, 74 |  |  | 49, 74 | 20 |
| toy_battle | gpt-6-luna | 1 | execution_error | 0 | 24 | 10, 15 |  |  |  | 15 |
| toy_battle | gpt-6-sol | 4 | execution_error | 6 | 24 | 53 | 112 |  | 53, 61 | 53, 61 |
| toy_battle | gpt-6.2-sol | 4 | exited | 18 | 24 | 20, 39 |  | 39 |  | 100, 140 |

## 原始日志路径

- calico · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/calico__claude-haiku-5-5/development/compute.0.stdout`
- calico · claude-opus-5 — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b41/calico__claude-opus-5/development/compute.0.stdout`
- calico · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/calico__claude-opus-5-5/development/compute.0.stdout`
- calico · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/calico__claude-sonnet-5-5/development/compute.0.stdout`
- calico · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/calico__gpt-5.6-sol/development/compute.0.stdout`
- calico · gpt-6-astra — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/calico__gpt-6-astra/development/compute.0.stdout`
- calico · gpt-6-luna — `outputs/v2/course_allgames_20261130/b41/calico__gpt-6-luna/development/compute.0.stdout`
- calico · gpt-6-sol — `outputs/v2/course_allgames_20261130/b41/calico__gpt-6-sol/development/compute.0.stdout`
- calico · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/b41/calico__gpt-6.2-sol/development/compute.0.stdout`
- cascadia · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b41/cascadia__claude-haiku-5-5/development/compute.0.stdout`
- cascadia · claude-opus-5 — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b41/cascadia__claude-opus-5/development/compute.0.stdout`
- cascadia · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b41/cascadia__claude-opus-5-5/development/compute.0.stdout`
- cascadia · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/b41/cascadia__claude-sonnet-5-5/development/compute.0.stdout`
- cascadia · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/cascadia__gpt-5.6-sol/development/compute.0.stdout`
- cascadia · gpt-6-astra — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/cascadia__gpt-6-astra/development/compute.0.stdout`
- cascadia · gpt-6-luna — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/cascadia__gpt-6-luna/development/compute.0.stdout`
- cascadia · gpt-6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/cascadia__gpt-6-sol/development/compute.0.stdout`
- cascadia · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/cascadia__gpt-6.2-sol/development/compute.0.stdout`
- century_a_new_world · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b42/century_a_new_world__claude-haiku-5-5/development/compute.0.stdout`
- century_a_new_world · claude-opus-5 — `outputs/v2/course_allgames_20261130/century_new_world_opus5_retry_20261201/b42/century_a_new_world__claude-opus-5/development/compute.0.stdout`
- century_a_new_world · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_a_new_world__claude-opus-5-5/development/compute.0.stdout`
- century_a_new_world · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_a_new_world__claude-sonnet-5-5/development/compute.0.stdout`
- century_a_new_world · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/b42/century_a_new_world__gpt-5.6-sol/development/compute.0.stdout`
- century_a_new_world · gpt-6-astra — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_a_new_world__gpt-6-astra/development/compute.0.stdout`
- century_a_new_world · gpt-6-luna — `outputs/v2/course_allgames_20261130/b42/century_a_new_world__gpt-6-luna/development/compute.0.stdout`
- century_a_new_world · gpt-6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_a_new_world__gpt-6-sol/development/compute.0.stdout`
- century_a_new_world · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_a_new_world__gpt-6.2-sol/development/compute.0.stdout`
- century_spice_road · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b42/century_spice_road__claude-haiku-5-5/development/compute.0.stdout`
- century_spice_road · claude-opus-5 — `outputs/v2/course_allgames_20261130/b42/century_spice_road__claude-opus-5/development/compute.0.stdout`
- century_spice_road · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b42/century_spice_road__claude-opus-5-5/development/compute.0.stdout`
- century_spice_road · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/b42/century_spice_road__claude-sonnet-5-5/development/compute.0.stdout`
- century_spice_road · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_spice_road__gpt-5.6-sol/development/compute.0.stdout`
- century_spice_road · gpt-6-astra — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_spice_road__gpt-6-astra/development/compute.0.stdout`
- century_spice_road · gpt-6-luna — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_spice_road__gpt-6-luna/development/compute.0.stdout`
- century_spice_road · gpt-6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_spice_road__gpt-6-sol/development/compute.0.stdout`
- century_spice_road · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/century_spice_road__gpt-6.2-sol/development/compute.0.stdout`
- clever · claude-haiku-5-5 — `outputs/v2/course_batch_20261130_b35_run/clever__claude-haiku-5-5/development/compute.0.stdout`
- clever · claude-opus-5 — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b35/clever__claude-opus-5/development/compute.0.stdout`
- clever · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b35/clever__claude-opus-5-5/development/compute.0.stdout`
- clever · claude-sonnet-5-5 — `outputs/v2/course_batch_20261130_b35_run/clever__claude-sonnet-5-5/development/compute.0.stdout`
- clever · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b35/clever__gpt-5.6-sol/development/compute.0.stdout`
- clever · gpt-6-astra — `outputs/v2/course_allgames_20261130/b35/clever__gpt-6-astra/development/compute.0.stdout`
- clever · gpt-6-luna — `outputs/v2/course_batch_20261130_b35_run/clever__gpt-6-luna/development/compute.0.stdout`
- clever · gpt-6-sol — `outputs/v2/course_allgames_20261130/b35/clever__gpt-6-sol/development/compute.0.stdout`
- clever · gpt-6.2-sol — `outputs/v2/course_batch_20261130_b35_run/clever__gpt-6.2-sol/development/compute.0.stdout`
- dominion · claude-haiku-5-5 — `outputs/v2/course_batch_20261130_b35_run/dominion__claude-haiku-5-5/development/compute.0.stdout`
- dominion · claude-opus-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/dominion__claude-opus-5/development/compute.0.stdout`
- dominion · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/dominion__claude-opus-5-5/development/compute.0.stdout`
- dominion · claude-sonnet-5-5 — `outputs/v2/course_batch_20261130_b35_run/dominion__claude-sonnet-5-5/development/compute.0.stdout`
- dominion · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/dominion__gpt-5.6-sol/development/compute.0.stdout`
- dominion · gpt-6-astra — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/dominion__gpt-6-astra/development/compute.0.stdout`
- dominion · gpt-6-luna — `outputs/v2/course_batch_20261130_b35_run/dominion__gpt-6-luna/development/compute.0.stdout`
- dominion · gpt-6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/dominion__gpt-6-sol/development/compute.0.stdout`
- dominion · gpt-6.2-sol — `outputs/v2/course_batch_20261130_b35_run/dominion__gpt-6.2-sol/development/compute.0.stdout`
- el_dorado · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b42/el_dorado__claude-haiku-5-5/development/compute.0.stdout`
- el_dorado · claude-opus-5 — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b42/el_dorado__claude-opus-5/development/compute.0.stdout`
- el_dorado · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b42/el_dorado__claude-opus-5-5/development/compute.0.stdout`
- el_dorado · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/b42/el_dorado__claude-sonnet-5-5/development/compute.0.stdout`
- el_dorado · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/el_dorado__gpt-5.6-sol/development/compute.0.stdout`
- el_dorado · gpt-6-astra — `outputs/v2/course_allgames_20261130/b42/el_dorado__gpt-6-astra/development/compute.0.stdout`
- el_dorado · gpt-6-luna — `outputs/v2/course_allgames_20261130/b42/el_dorado__gpt-6-luna/development/compute.0.stdout`
- el_dorado · gpt-6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b42/el_dorado__gpt-6-sol/development/compute.0.stdout`
- el_dorado · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/b42/el_dorado__gpt-6.2-sol/development/compute.0.stdout`
- gizmos · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b43/gizmos__claude-haiku-5-5/development/compute.0.stdout`
- gizmos · claude-opus-5 — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b43/gizmos__claude-opus-5/development/compute.0.stdout`
- gizmos · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/gizmos__claude-opus-5-5/development/compute.0.stdout`
- gizmos · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/b43/gizmos__claude-sonnet-5-5/development/compute.0.stdout`
- gizmos · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/gizmos__gpt-5.6-sol/development/compute.0.stdout`
- gizmos · gpt-6-astra — `outputs/v2/course_allgames_20261130/b43/gizmos__gpt-6-astra/development/compute.0.stdout`
- gizmos · gpt-6-luna — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/gizmos__gpt-6-luna/development/compute.0.stdout`
- gizmos · gpt-6-sol — `outputs/v2/course_allgames_20261130/b43/gizmos__gpt-6-sol/development/compute.0.stdout`
- gizmos · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/gizmos__gpt-6.2-sol/development/compute.0.stdout`
- harmonies · claude-haiku-5-5 — `outputs/v2/course_batch_20261130_b35_run/harmonies__claude-haiku-5-5/development/compute.0.stdout`
- harmonies · claude-opus-5 — `outputs/v2/course_allgames_20261130/b35/harmonies__claude-opus-5/development/compute.0.stdout`
- harmonies · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/harmonies__claude-opus-5-5/development/compute.0.stdout`
- harmonies · claude-sonnet-5-5 — `outputs/v2/course_batch_20261130_b35_run/harmonies__claude-sonnet-5-5/development/compute.0.stdout`
- harmonies · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/b35/harmonies__gpt-5.6-sol/development/compute.0.stdout`
- harmonies · gpt-6-astra — `outputs/v2/course_allgames_20261130/b35/harmonies__gpt-6-astra/development/compute.0.stdout`
- harmonies · gpt-6-luna — `outputs/v2/course_batch_20261130_b35_run/harmonies__gpt-6-luna/development/compute.0.stdout`
- harmonies · gpt-6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/harmonies__gpt-6-sol/development/compute.0.stdout`
- harmonies · gpt-6.2-sol — `outputs/v2/course_batch_20261130_b35_run/harmonies__gpt-6.2-sol/development/compute.0.stdout`
- jaipur · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b41/jaipur__claude-haiku-5-5/development/compute.0.stdout`
- jaipur · claude-opus-5 — `outputs/v2/course_allgames_20261130/b41/jaipur__claude-opus-5/development/compute.0.stdout`
- jaipur · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b41/jaipur__claude-opus-5-5/development/compute.0.stdout`
- jaipur · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/b41/jaipur__claude-sonnet-5-5/development/compute.0.stdout`
- jaipur · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/b41/jaipur__gpt-5.6-sol/development/compute.0.stdout`
- jaipur · gpt-6-astra — `outputs/v2/course_allgames_20261130/b41/jaipur__gpt-6-astra/development/compute.0.stdout`
- jaipur · gpt-6-luna — `outputs/v2/course_allgames_20261130/b41/jaipur__gpt-6-luna/development/compute.0.stdout`
- jaipur · gpt-6-sol — `outputs/v2/course_allgames_20261130/b41/jaipur__gpt-6-sol/development/compute.0.stdout`
- jaipur · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/jaipur__gpt-6.2-sol/development/compute.0.stdout`
- machi_koro · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/machi_koro__claude-haiku-5-5/development/compute.0.stdout`
- machi_koro · claude-opus-5 — `outputs/v2/course_allgames_20261130/b43/machi_koro__claude-opus-5/development/compute.0.stdout`
- machi_koro · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b43/machi_koro__claude-opus-5-5/development/compute.0.stdout`
- machi_koro · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/machi_koro__claude-sonnet-5-5/development/compute.0.stdout`
- machi_koro · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/machi_koro__gpt-5.6-sol/development/compute.0.stdout`
- machi_koro · gpt-6-astra — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/machi_koro__gpt-6-astra/development/compute.0.stdout`
- machi_koro · gpt-6-luna — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/machi_koro__gpt-6-luna/development/compute.0.stdout`
- machi_koro · gpt-6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/machi_koro__gpt-6-sol/development/compute.0.stdout`
- machi_koro · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/machi_koro__gpt-6.2-sol/development/compute.0.stdout`
- patchwork · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b41/patchwork__claude-haiku-5-5/development/compute.0.stdout`
- patchwork · claude-opus-5 — `outputs/v2/course_allgames_20261130/b41/patchwork__claude-opus-5/development/compute.0.stdout`
- patchwork · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b41/patchwork__claude-opus-5-5/development/compute.0.stdout`
- patchwork · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/b41/patchwork__claude-sonnet-5-5/development/compute.0.stdout`
- patchwork · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/patchwork__gpt-5.6-sol/development/compute.0.stdout`
- patchwork · gpt-6-astra — `outputs/v2/course_allgames_20261130/b41/patchwork__gpt-6-astra/development/compute.0.stdout`
- patchwork · gpt-6-luna — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b41/patchwork__gpt-6-luna/development/compute.0.stdout`
- patchwork · gpt-6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b41/patchwork__gpt-6-sol/development/compute.0.stdout`
- patchwork · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b41/patchwork__gpt-6.2-sol/development/compute.0.stdout`
- splendor · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b43/splendor__claude-haiku-5-5/development/compute.0.stdout`
- splendor · claude-opus-5 — `outputs/v2/course_allgames_20261130/b43/splendor__claude-opus-5/development/compute.0.stdout`
- splendor · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/splendor__claude-opus-5-5/development/compute.0.stdout`
- splendor · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/b43/splendor__claude-sonnet-5-5/development/compute.0.stdout`
- splendor · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/splendor__gpt-5.6-sol/development/compute.0.stdout`
- splendor · gpt-6-astra — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/splendor__gpt-6-astra/development/compute.0.stdout`
- splendor · gpt-6-luna — `outputs/v2/course_allgames_20261130/b43/splendor__gpt-6-luna/development/compute.0.stdout`
- splendor · gpt-6-sol — `outputs/v2/course_allgames_20261130/b43/splendor__gpt-6-sol/development/compute.0.stdout`
- splendor · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/b43/splendor__gpt-6.2-sol/development/compute.0.stdout`
- stone_age · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b43/stone_age__claude-haiku-5-5/development/compute.0.stdout`
- stone_age · claude-opus-5 — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b43/stone_age__claude-opus-5/development/compute.0.stdout`
- stone_age · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b43/stone_age__claude-opus-5-5/development/compute.0.stdout`
- stone_age · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/b43/stone_age__claude-sonnet-5-5/development/compute.0.stdout`
- stone_age · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b43/stone_age__gpt-5.6-sol/development/compute.0.stdout`
- stone_age · gpt-6-astra — `outputs/v2/course_allgames_20261130/makeup_20261201/b43/stone_age__gpt-6-astra/development/compute.0.stdout`
- stone_age · gpt-6-luna — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b43/stone_age__gpt-6-luna/development/compute.0.stdout`
- stone_age · gpt-6-sol — `outputs/v2/course_allgames_20261130/b43/stone_age__gpt-6-sol/development/compute.0.stdout`
- stone_age · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b43/stone_age__gpt-6.2-sol/development/compute.0.stdout`
- targi · claude-haiku-5-5 — `outputs/v2/course_allgames_20261130/b42/targi__claude-haiku-5-5/development/compute.0.stdout`
- targi · claude-opus-5 — `outputs/v2/course_allgames_20261130/b42/targi__claude-opus-5/development/compute.0.stdout`
- targi · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b42/targi__claude-opus-5-5/development/compute.0.stdout`
- targi · claude-sonnet-5-5 — `outputs/v2/course_allgames_20261130/b42/targi__claude-sonnet-5-5/development/compute.0.stdout`
- targi · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b42/targi__gpt-5.6-sol/development/compute.0.stdout`
- targi · gpt-6-astra — `outputs/v2/course_allgames_20261130/b42/targi__gpt-6-astra/development/compute.0.stdout`
- targi · gpt-6-luna — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b42/targi__gpt-6-luna/development/compute.0.stdout`
- targi · gpt-6-sol — `outputs/v2/course_allgames_20261130/b42/targi__gpt-6-sol/development/compute.0.stdout`
- targi · gpt-6.2-sol — `outputs/v2/course_allgames_20261130/b42/targi__gpt-6.2-sol/development/compute.0.stdout`
- toy_battle · claude-haiku-5-5 — `outputs/v2/course_batch_20261130_b35_run/toy_battle__claude-haiku-5-5/development/compute.0.stdout`
- toy_battle · claude-opus-5 — `outputs/v2/course_allgames_20261130/makeup_retry2_20261201/b35/toy_battle__claude-opus-5/development/compute.0.stdout`
- toy_battle · claude-opus-5-5 — `outputs/v2/course_allgames_20261130/b35/toy_battle__claude-opus-5-5/development/compute.0.stdout`
- toy_battle · claude-sonnet-5-5 — `outputs/v2/course_batch_20261130_b35_run/toy_battle__claude-sonnet-5-5/development/compute.0.stdout`
- toy_battle · gpt-5.6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/toy_battle__gpt-5.6-sol/development/compute.0.stdout`
- toy_battle · gpt-6-astra — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/toy_battle__gpt-6-astra/development/compute.0.stdout`
- toy_battle · gpt-6-luna — `outputs/v2/course_batch_20261130_b35_run/toy_battle__gpt-6-luna/development/compute.0.stdout`
- toy_battle · gpt-6-sol — `outputs/v2/course_allgames_20261130/makeup_20261201/b35/toy_battle__gpt-6-sol/development/compute.0.stdout`
- toy_battle · gpt-6.2-sol — `outputs/v2/course_batch_20261130_b35_run/toy_battle__gpt-6.2-sol/development/compute.0.stdout`
