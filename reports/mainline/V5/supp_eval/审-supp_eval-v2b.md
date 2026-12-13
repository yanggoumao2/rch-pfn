# 审：补充评估 supp_eval v2b（1f5eba1c / test 30ba6cc1）对旧版 66254de8 / 40b0ee22

reviewer（新团队），HP 2026-12-13 约 16:3x 写。只读，没改别人文件，没碰 HP。
材料：method/supp_eval_v2/supp_eval.py（1f5eba1c）、test_supp_eval.py（30ba6cc1）；旧版 team-20261212/method/supp_eval/（66254de8、40b0ee22）；交付说明 method/supp_eval-集成检查结果.md（66438fc5）；口径 lead/裁定-间隙覆盖口径.md（8c198a40）；主仓库 src/rch_pfn（88ec556 工作区，只读）。
证据等级：【代码核实】/【实测】/【判断】。

## 结论
**可以用，三个重点都过。** 没发现会影响判定的问题；有 3 条小事要在揭盲前补。

## 重点 1：孔 C 的 μ、Σ、覆盖代码确实没动【代码核实】
- 逐行 diff：supp_eval.py 只有 6 处改动，分别是文件头说明、新增 `_normal_cdf` 和 `clearance_mixture` 两个函数、读间隙真值 c_true 的 3 行、single 和 forwards 两个分支各加一个 `clear = ...`、写行时把旧的两行间隙均值/标准差换成 `clearance_mixture(...)`、summarize 的 block 加间隙统计。
- `hole_uv_moments`、`mixture_moments`、`ensemble_moments`、`coverage_stats`（m² ≤ 5.991、det^{1/4}）、写 mu_uv_mm / sigma_uv_mm2 那一行、forwards 分支的种子/train 模式/_noise 处理、summary 里孔 C 的 coverage / median_det / median_error：**逐字未变**。
- 小改动：summary 的 block 新增的变量也叫 out，但只是内部局部变量，外层的 out 不受影响。

## 重点 2：混合 CDF 与全方差算得对【代码核实 + 实测】
- 和训练的口径一致【代码核实】：训练损失 clearance_nll 用的是 `mixture_log_prob(logits, normal_log_prob(clearance_mean, clearance_std, target))`，也就是 softmax(logits) 加权的混合正态（losses.py 450–457）。脚本用的 `belief.weights` 就是 `logits.softmax(-1)`（schema.py 435）；clearance_mean、clearance_std 单位是 mm，std ≥ 0.01，不会除零（model.py 278–279）。真值 target.clearance 和训练用的是同一个字段。所以覆盖是在训练打分的同一个分布上算的，和裁定第 1 条一致。
- 公式：均值 Σwᵢmᵢ；方差 Σwᵢ(sᵢ² + (mᵢ−μ)²)（全方差）；PIT = ΣwᵢΦ((t−mᵢ)/sᵢ)；覆盖 = 0.025 ≤ PIT ≤ 0.975，等价于真值落在混合分布的 2.5%–97.5% 分位之间。权重先归一化。
- O5：9 次前向的权重各除以 9 后拼成一个大混合（与 mainline_eval 第 124 行孔 C 的做法一致），它的矩等于对 9 次前向用全方差公式，单测有核对。符合裁定第 3 条。
- 我的独立数值核对【实测，Cage CPU】：从源码里只抽出这两个函数（不用 torch），随机生成 300 个混合（1–19 个模式，其中 1/3 用没归一化的权重模拟 O5）。在 40 万点网格上数值积分，算出密度、CDF、均值、方差、2.5%/97.5% 分位，和脚本逐项比：**0 处不一致**（均值差 < 1e-6、标准差差 < 1e-5、PIT 差 < 1e-4、覆盖判断一致）。脚本：reviewer/ops/chk_supp_mix.py（f72f71eb）。
- 两个只报告项（均值 ± 1.96 × 总标准差、旧的加权平均标准差）各自单独算，不进主口径。符合裁定第 2 条。

## 重点 3：测试集守卫没被削弱【代码核实】
- `TEST_SPLITS`、`guard_split`（测试集先查 v5_unblind_check.py 白名单，模块不存在就拒绝）、main 里"在读任何东西之前先 guard_split"的调用：**和旧版逐字相同**。
- 测试文件只在末尾追加了 5 个新单测，旧的 7 个（含 3 个守卫单测：缺模块拒绝、白名单放行、名单被改拒绝）一字未动，合计 12 个，与 HP 实测 12/12 对得上（HP 结果按 method 交付说明，我没有复跑：Cage 本地没有 torch / pytest）。

## 小事（揭盲前补，不影响判定）
1. **口径裁定写的版本号不对**：裁定-间隙覆盖口径.md（8c198a40）的依据写的是 v2 的 591a73b7，实际要用的是 v2b 1f5eba1c。建议组长追加一行写明"执行版本 = supp_eval.py 1f5eba1c / test 30ba6cc1"。
2. **v2b 的间隙这一路还没在真模型输出上跑过**（只跑了单测）。风险是：val 集里如果 target.clearance_valid 全是 False，或者 O1 的 target 根本不带 clearance，脚本**不会报错**，summary 只是悄悄少几个间隙键。建议揭盲前在 v5smoke val 上补 method 说的那次集成检查（O1 路，只用 CPU），并加一个断言：间隙有标签的行数（clearance_rows）> 0、数值都有限。
3. **交付说明（66438fc5）的顺序容易看错**：v2b 那行（12/12）后面又跟了一行"状态：11/11"，那是 v2 的。建议 method 在补记里注明"最终候选 = v2b"。
- 另外（不用改）：forwards 分支里的 `belief = None` 已经没人用了；`_normal_cdf` 是逐个元素用 Python 循环算的，每行最多 9×8 个点，速度没问题。

## 局限
- 没在 HP 上复跑单测，也没有在真检查点上跑，第 2 条就是为此提的。
- 间隙真值本身的定义（物理半径间隙还是标签间隙）沿用训练，不在本审范围内；判断：只要和训练同一字段，覆盖口径就自洽。
