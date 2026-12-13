# 补充评估脚本（supp_eval）集成检查结果 — method（新团队），HP 2026-12-13

给组长审：这是要追加到 OLD/method/supp_eval/说明.md "集成结果" 一节的内容（旧文件未改）。

**最终候选 = v2b：supp_eval.py 1f5eba1c、test_supp_eval.py 30ba6cc1（HP 单测 12/12；reviewer 审过 a20c1943）。** v2（591a73b7、e6b691ce，HP 单测 11/11）是对齐裁定前的旧版，作废。另见 V5无间隙标签-发现.md：V5 数据没有间隙标签，§3.6 间隙覆盖在 V5 上算不出。

## 结论（大白话）
集成检查**通过**（PASS=true，实测）。补充评估脚本在 HP 上用 v5smoke 留出组跑通：
- 和主评估脚本 mainline_eval 算出的均值完全对得上（单次模式最大差 1.6e-7 mm，多次前向模式 2.7e-8 mm，都是浮点误差级），回合编号逐行对齐；
- 测试集被正确拒绝（HP 上还没部署 v5_unblind_check.py，脚本宁可不跑），没有 dropout 的模型走多次前向被正确拒绝；
- 重复跑结果一模一样，9 次前向都保留、dropout 确实起作用，全方差公式用保留的 9 次前向复算一致。
判定用的孔 C 的 μ、Σ、覆盖率部分**不用改**。间隙读出（第 3.6 节，只报告）有缺陷：标准差偏小、O5 不出、算不出间隙覆盖率。已出新副本 supp_eval_v2/，只改间隙部分，揭盲前定；见"间隙读出"一节。不影响任何已有结论。

## 证据（实测，HP 只读查看 16:04）
- 文件：/home/yxy/data/projects/rch-pfn-team/method2/supp_eval/int-out/integration.json（第一次集成检查，pid 1613255，15:53:11 写出），日志 integration.log。
- 脚本 sha（HP 与 Cage 存档一致，均未改）：supp_eval.py 66254de8…、integration_hp.py 92388983…、test_supp_eval.py 40b0ee22…。单测 7/7（method4 15:47 实测，本次未重跑）。

| 项 | 数 | 门槛（integration_hp.py） |
|---|---|---|
| 行数 single / forwards | 216 / 216 | 与 mainline_eval 行数相同 |
| single 均值 vs mainline_eval q1 offset_uv_mm 最大差 | 1.59e-7 mm | < 1e-3 |
| forwards 集成均值 vs mainline_eval k_q1_uv["9"] 最大差 | 2.70e-8 mm | < 1e-3 |
| 回合 / 系统编号对齐 | 是 | 必须是 |
| 重复跑（前 3 行）Σ 最大差 | 0.0 | = 0 |
| 9 次前向之间均值标准差中位数 | 0.034 mm | > 0（证明 dropout 在起作用） |
| 全方差公式复算最大差 | 4.4e-16 | < 1e-9 |
| Σ 最小特征值 | 0.0145 mm² | > 0 |
| 全部有限 | 是 | 必须是 |
| 只含留出组 | 是 | 必须是 |
| 测试集请求 | 被拒："v5_unblind_check.py missing"，没写输出目录 | 必须拒 |
| 无 dropout 模型走 forwards | 被拒（同 mainline_eval 规则） | 必须拒 |

参考数字（只为走通代码，**不是结果**）：single（v5smoke t1-O2L2-s1，两轮 8 模式）覆盖 96.8%、det^{1/4} 中位 0.206 mm、误差中位 0.204 mm；forwards 用的是**随机初始化**的 O5 结构检查点，覆盖 100%、det^{1/4} 中位 0.957 mm、误差中位 0.701 mm，没有任何意义。

## 第二次重跑（pid 1640014，int-out2）
method4 15:47 起的重复检查，16:18:33 跑完，PASS=true（实测）。两次的 integration.json **逐字节相同**（sha256 都是 5dcd5269…）；三组逐回合输出 episodes.jsonl（single-O2L2、forwards-o5rand、forwards-o5rand-rep）也逐字节相同（cmp，HP 16:20 只读查，look3.sh）。随机初始化的 O5 检查点两次都用 torch.manual_seed(0) 生成，所以连它也一致：整条流程可完全复现。

## 待办 / 小毛病（代码核实；判断：都不影响判定用的 μ、Σ、覆盖率）
1. **间隙（clearance）两处问题，已出新副本 supp_eval_v2/（待 HP 单测）**，详见下节。
2. （并入第 1 条）
3. 集成检查的"只含留出组"只查了 single 的行，没查 forwards 的行（两者同一数据同一 split，判断风险很低）；重复检查只比 Σ 没比 μ。不值得为此重跑。
4. 旧说明里已列的两处仍未定、**揭盲前必须写定**：O1 取"整个混合的 μ、Σ"这一措辞要 design/审稿人确认；用哪个查询时刻（v5smoke val 每回合多时刻，共 216 行）修订 10 没写。
5. 真的 O5 检查点训完后，建议先在 V5 val 上跑一次（旧说明已建议）。
6. 正式部署前 test split 的白名单路径只在单测里用 d428094 拷贝测过，HP 部署 v5_unblind_check.py 后要再实测一次放行和拒绝。

## 间隙读出：问题、影响、改法（代码核实 + 判断）
**问题 A：标准差取法不对。** 模型的间隙头每个模式出一个正态（均值、标准差），训练时按"模式加权的混合正态"打分（src/rch_pfn/losses.py clearance_nll：mixture_log_prob(belief.logits, …)）。所以模型给出的间隙预测分布就是这个混合。旧脚本报的 clearance_std 是"各模式标准差的加权平均"，漏了模式之间均值的散布，比混合分布的真实标准差**偏小**（各模式均值不同时一定偏小，单模式时相等）。
**问题 B：O5 没有间隙读出，是缺陷，不是设计。** V5-O5-s0.yaml 和 O1 一样有 clearance_readout_mm: [0.245, 0.57]，模型输出间隙。旧脚本只是在 forwards 分支把 belief 置空，顺手丢掉了间隙读出。修订 10 第 3.6 节没说只报 O1。
**问题 C（顺带发现）：旧脚本算不出第 3.6 节要的"间隙覆盖率"。** 它只输出间隙的均值和标准差，没输出真值，也没输出是否覆盖。
**影不影响已有结论：不影响（判断，有依据）。**
1. 第 3.6 节是"只报告、不作结论"；
2. 判定用的孔 C 的 μ、Σ、覆盖率、det^{1/4} 和间隙代码是分开的，v2 一行没动；
3. 到现在没有任何地方报过用旧脚本算的间隙数（代码核实：主仓库 88ec556 用 git grep 查 supp_eval、clearance_std、clearance_mean_mm，supp_eval 只出现在修订 10 的文字里，旧脚本从未提交，没有任何已提交的判定、报告用到它的输出）：集成检查 integration.json 里没有间隙项；V5 也还没揭盲，没跑过 val/test 的补充评估。
**要不要改：建议改，揭盲前定（判断）。** 理由是第 3.6 节预注册了要报"间隙覆盖率"，旧脚本给不出来；而且用偏小的标准差算覆盖，会让覆盖率系统性偏低，正好偏向论点"范围外不自知"，这是对我们有利方向的偏差，必须避免。
**v2 改法（team-20261213/method/supp_eval_v2/，supp_eval.py 591a73b7，test_supp_eval.py e6b691ce）：**
- clearance_mean_mm、clearance_std_mm 改成混合分布的精确均值和标准差（全方差，和孔 C 的 μ、Σ 同一取法）；旧算法保留为 clearance_std_avg_mm，方便对照。
- 有间隙真值（target.clearance_valid）时加 clearance_true_mm、clearance_pit（混合分布在真值处的累积概率）和 clearance_covered（落在混合分布中间 95% 区间，即 0.025 ≤ pit ≤ 0.975）。summary 加 clearance_rows、clearance_coverage、clearance_median_std_mm。
- O5：9 次前向的所有模式按"模式权重 ÷ 9"合成一个大混合，它的均值、方差正好等于对 9 次前向用全方差公式（单测核对过等式）。
- 孔 C 的 μ、Σ、覆盖率代码一行没动。
- 新增 4 个单测：混合矩和 40 万点蒙特卡洛一致、比旧平均大；pit 门槛（1.95σ 覆盖，1.97σ 不覆盖）、混合 pit 和蒙特卡洛一致；O5 合成等于全方差；summary 只统计有真值的行。旧 7 个照留。
- **覆盖口径已由组长裁定**（team-20261213/lead/裁定-间隙覆盖口径.md）：主口径 = 混合分布中间 95%（clearance_covered）；均值 ± 1.96 × 总标准差（clearance_covered_total_1p96）和旧加权平均标准差（clearance_covered_avg_1p96）只报告。v2 已对齐：supp_eval.py 1f5eba1c、test_supp_eval.py 30ba6cc1（12 个单测）；HP 单测 12/12 通过（实测，组长批准执行 hp_test_v2b.sh e5574377，HP 目录 rch-pfn-team/method-1213/supp_eval_v2b/，三个 sha 一致）。这是候选版本。
- 状态：HP 单测**11/11 通过**（实测，HP 约 16:20，组长批准后执行 hp_test_v2.sh b81c8432；HP 新目录 /home/yxy/data/projects/rch-pfn-team/method-1213/supp_eval_v2/ 里三个文件 sha 与本地一致：591a73b7、e6b691ce、ff06d33d；用时 5.6 秒）。HP 跑过后，若要正式用，还应在 v5smoke val 上补一次集成检查（O1 路，看间隙数有限、行数对），这次没做。

## 补记
- HP 16:20：1640014 已自然结束（组长裁定不停）。HP 上补充评估相关目录：method2/supp_eval/（旧版，未动）、method-1213/supp_eval_v2/（v2 591a73b7，11/11）、method-1213/supp_eval_v2b/（候选 v2b 1f5eba1c，12/12）。
- 本次没做：v2b 的 HP 集成检查（v5smoke val，O1 路看间隙数有限、行数对）。若组长要正式用 v2b，建议补这一次（只用 CPU，约 25 分钟），脚本另行请示。
