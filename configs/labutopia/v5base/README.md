# V5-N1 各臂基础配置（method，2026-12-12）

放进仓库时整个目录拷到 `configs/labutopia/v5/`（相对路径 `../v4/sim_force.yaml` 按此位置写）。`Bonly.yaml` 就是仓库里已有的 `configs/labutopia/v5/bonly.yaml`（组长的文件，原样拷来，它 base `O1.yaml`）；进仓库时用已有那份，不要重复。数据根目录、训练系统（layout / `train.train_system_ids`）和种子由 design 在每个种子的配置里设。

证据等级：【实测】= HP CPU 用 `ops/method_flops.py` 在 v4 val 16 条记录上测（形状与 v5 相同的转子查询；FLOPs 只取决于形状）；【代码核实】= 读代码/单测。

## 共同部分（`common.yaml`）
base `../v4/sim_force.yaml`：r5 sim_force 训练（tracking residual、孔偏移打分、15000 步、batch 8、lr 3e-5）+ v4 转子查询时刻。各臂训练步数、学习率、数据完全相同，只差模型字段（Bonly 另差证据窗口）。

## 各臂
| 臂 | 文件 | 与 common 的差别 | 参数【实测】 | 推断 GFLOP/条【实测】 | 间隙 |
|---|---|---|---|---|---|
| M | M.yaml | draws K=9 + 改法B + 改法A + clearance_state，先验 [0.17,0.95]，每 3 个候选 1 个先验值 | 11,180,926 | K=9：115.1 | 状态 + 监督（clearance_weight 1.0） |
| Mwide | Mwide.yaml | M，先验 [0.17,1.50]（敏感性分析，只报告，s0–s2） | 11,180,926 | K=9：115.1 | 同 M |
| O1 | O1.yaml | rounds 1 | 10,971,259（−1.9%） | 24.8 | 无 |
| O2 | O2.yaml | second_pass recurrent，recurrent_loops 8（新字段，见下） | 10,975,355（−1.8%） | 118.1（M 的 1.026） | 无 |
| O3 | O3.yaml | rounds 1，core_layers 66 | 58,356,859（5.2 倍，如实报） | 114.5（0.994） | 无 |
| O4 | O4.yaml | M 去掉改法A，second_pass score | 11,049,598（−1.2%） | 31.7 | 同 M |
| O4b | O4b.yaml | M 去掉改法A，second_pass late_fusion（含残差摘要） | 11,181,950（+0.009%） | 114.1（0.991） | 同 M |
| O5 | O5.yaml | O1 + dropout 0.1；测试时 K 次前向取平均 | 同 O1 | 每次 24.8，K 次 = K×24.8 | 无 |
| shared_read | shared_read.yaml | M 去掉改法A，second_pass shared_read（描述性，只报告） | 11,246,719 | 40.7 | 同 M |
| Bonly | Bonly.yaml | O1 + history_after_phase transfer, occurrence 2 | 同 O1 | ≤ 24.8（证据更短；按 O1 窗口测为 24.8） | 无 |

原始数据：`../flops-v5base.json`（含 O2 4/5/6 次、O3 12/24/36/48 层的探测）、`../flops-v5final.json`（M 在 K=1/9/17/33：34.7/115.1/195.5/356.3）。

## 需要组长确认的三处（与任务描述不同）
1. **O3 的层数**：任务写 core_layers 12，但实测 12 层只有 33.8 GFLOP，是 M 的 0.29，不满足论点2 "计算量 ±10%"。每加一层核心 +1.49 GFLOP【实测，12/24/36/48 层线性】，对齐 M 需要 66 层（约 58 M 参数）。66 层、lr 3e-5、15000 步能否训稳、单步时间约为 O1 的 4–5 倍，需要冒烟确认。备选：保留 12 层并如实写"O3 只对齐到 0.29"（那它就回答不了"只是网络更深"）。
2. **O2 的循环次数**：现有 recurrent 只多读一次（43.7 GFLOP，M 的 0.38）。论点2 要求同参数、同算力，所以我加了字段 `recurrent_loops`（默认 1 = v4 循环臂，逐位不变），第二遍用同一核心接着上一读的输出再读，不给假设；每多一次 +10.6 GFLOP，8 次 = 118.1（1.026）。单测 `test_recurrent_loops_add_blind_rereads_and_no_parameters`：读取次数、参数不变、默认逐位不变、对第一遍信念仍然盲。
3. **O5 的实现**：论点2 写"随机失活采样或输入扰动"。我选随机失活（MC dropout）：O1 加 dropout 0.1 训练，评估器 `--k-mode forwards` 做 K 次带失活的前向、等权混合。代价：O5 要单独训（3 个种子），训练目标与 O1 略有不同。备选：输入扰动可直接复用 O1 的检查点、不用另训，但扰动幅度要另定一个数（没有依据）。

## 间隙监督（按预注册第 5 节）
只有接收先验的臂（M、Mwide、O4、O4b、shared_read）开 clearance_state，并有间隙监督（`train.clearance_weight` 1.0）；O1、O2、O3、O5、Bonly 不开。理由：间隙输出头的参数化（中心、半宽）来自先验区间，给 O1–O3 开就把先验范围带进去了，违反第 5 节"O1–O3、O5 不接收任何间隙先验"。
**一个要写明的混杂**：M 比 O1–O3 多一个间隙辅助监督信号。"M 赢 O1–O3"里它和先验信息差一起存在；敏感性分析 Mwide 去掉的是先验范围，但不去掉间隙监督本身。若审稿人要求，可以给 O1–O3 加一个与先验无关的间隙读出头（例如以训练族间隙的均值和极差做中心和半宽），改动小，需在 v5 训练前定。

## 文件
common.yaml、M.yaml、Mwide.yaml、O1.yaml、O2.yaml、O3.yaml、O4.yaml、O4b.yaml、O5.yaml、shared_read.yaml、Bonly.yaml；probe/ 是测层数和循环次数用的临时配置，不进仓库。
