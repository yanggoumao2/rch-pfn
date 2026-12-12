# 规则页：检验 (b) 在新 M 上的读法（diagnose，2026-12-13；在新 M 冒烟开跑前交组长）

写定时间：新 M 还没有任何检查点，也没有任何 V5 结果。

## 1. 改什么、不改什么
- **不改**：已提交的 `verify_score_check.py`（cd7b16e，sha256 d439c588…）逐字不动。旧 M 走原路径，逐位不变，旧测试全部通过。
- **新增文件**：`scripts/p_layer_v3/verify_score_check_newm.py`，只替换 `run` 这一步，也就是"每条记录的分数从哪里来"。
  - 它写出的行与旧脚本字段相同：error、s_min、s_w、s_base、family 等，另加 score_source。
  - 统计和判定仍用 `verify_score_check.py summarize` 原样完成。
  - 误差、基准 s_base、三道检查（n*、揭盲、测试集只评一次）都直接 import 旧文件里的同一份函数。

## 2. 新 M 上的分数
- **新 M 的拟合项**：在原始物理信号空间里预演，按通道噪声归一，加到候选分数 s_k 上。它的算法与旧 M 不同：旧 M 是在记号空间里除以证据记号的均方值，见 model.py 第 799–802 行。所以新脚本**不复算**，直接读模型输出的逐候选拟合项：
  - 字段：`ModelOutput.verification_fit`，形状 [B,K]。值越大拟合越好；不乘可学系数；剪掉多余候选时同步剪掉。method 已确认（2026-12-13）：fit_k = −mean_{有效步 t, 通道 c} (r_{k,t,c} / σ_c)²。其中 r 是实际物理信号减去候选 k 的预演；σ_c 是在 A–D 训练集上估出的逐通道噪声，作为缓冲区存进检查点，不可学。所以 r_k = −fit_k ≥ 0，是 χ² 型的绝对量。
  - r_k = −fit_k，越大表示验算越差。
  - **主分数 s_min = min_k r_k**；s_w = Σ_k w_k r_k 只报告。
- **不用学出来的候选分数 s_k**：新 M 的权重是 softmax(s)，对平移不变，s 的绝对水平在回合之间不可比。(b) 比的是回合之间，所以只能用绝对量 fit_k。s_k 用来测回合内的排序，那属于修订 9 冒烟第 4 条和 H-C2c 第 3 条，不属于 (b)。
- **拒绝运行的情形**：模型输出里没有 `verification_fit`，就拒绝运行（例如旧 M 检查点）。拟合项形状不对或含非有限值，也拒绝。

## 3. 不变
误差（最终混合均值的 C 孔 u/v 偏移）、基准 ρ_base（第一遍混合协方差投影到 u/v 后取迹的平方根）、查询时刻（0% 为主）、族内 Fisher z、种子合并、按系统重抽、ρ ≥ 0.30、下限 > 0、ρ − ρ_base > 0、有效回合 ≥ 100、只在范围外测试集上判一次、开发集在 n* 之后只预览：全部照修订 8 和 cd7b16e。

## 4. 代码与测试
- `scripts/p_layer_v3/verify_score_check_newm.py`，sha256 见下。
- `tests/test_verify_score_check_newm.py`，6 个测试，全部用合成数据：
  - 分数就是拟合项取负号（并核对权重归一）；
  - 拟合项整体变差时分数随之变大（绝对量，区别于 softmax 分数）；
  - 形状不对、含非有限值时拒绝；
  - 没有该字段的输出被拒绝；
  - n* 检查和"只评一次"检查都在加载之前生效，已有文件不被覆盖；
  - 新脚本写出的行能被旧 summarize 原样读入并给出判定。
- 实测：HP 测试副本上 37 个测试全部通过，包括旧 (b) 的 15 个和 hyp_mech_gate 的 16 个，ruff 通过。旧文件 sha 仍为 d439c588，未变。
- **待补**：method 的新 M 副本建好后：
  1. ~~确认字段名和公式~~：已确认，字段名不变，sha 不变。
  2. 用新 M 冒烟快照在内部留出组上试走一遍，结果交组长（等 method 通知代码写进副本）。

---
组长提交说明（HP 约 02:20）：揭盲前提交。scripts/p_layer_v3/verify_score_check_newm.py sha256 b692eeee980f8a3713181f5014e6f893f40a5905d08de6f5366a7951cfc93957；tests/test_verify_score_check_newm.py bf2610656294aa80fe87ff7a1866374c5c363ba905ed8ac36c4dd8e65715894a；旧 verify_score_check.py 未改（d439c588）。HP 主项目仓库内 37 个测试通过、ruff 通过。字段 verification_fit 已由 method 确认。
