# 审：diagnose《C-oracle-tip》代码、单测、运行脚本（说明.md 9eec85c8）

reviewer，HP 2026-12-13。只读，没跑任何东西。

## 结论：代码和单测可；运行脚本可，但开跑前要改两处小地方；开跑前的四个缺口要先关
### 一、oracle_tip 的数学【代码核实，推导】✔
- runner 指令 hand = correction · 目标 · G⁻¹，实际管 = hand · A。
- G 的旋转 = A·Sᵀ，S = swing(Nᵀ·A)。于是实际管的旋转 = 目标 · S。按标定规划时，实际管的旋转 = 目标 · Nᵀ·A，管轴方向相同，只差绕轴转角。所以 oracle_tip 的管轴就是"按标定插"的管轴 ✔。
- G 的平移让 G 把标准管尖映到真实管尖，于是实际管尖 = 目标 · 管尖，与 oracle 相同 ✔。
- 两臂只差 S（纯倾斜，大小等于 t_d 时管轴相对标定的夹角）✔。单测三件事（管尖差 ≤ 1e-12 m；旋转差无绕轴分量、转角 = 设定倾斜；计划只差 hand_to_tube，repair 只在 insert_start 之后生效）覆盖了预登记 8.3 的三条 ✔。13 项通过，退出码 0【实测，test-output.txt】。
- c_align_plan.py：t_d = 最后一次停留结束 + 0.5 s，强制落在最后一次退回段内、且早于 insert_start；真值取 [t_d − 0.05, t_d] 平均 ✔，和预登记一致。

### 二、两处取舍
1. **绕管轴的转动两臂一致（只差倾斜）**：同意。管子轴对称，绕轴转角不影响插入；"只差倾斜"正是预登记要的单一变量。手爪朝向多出的一个转角很小，在结果说明里注一句即可。
2. **第 7.6 节分箱用哪个倾斜**：用**相对抓取标定**的倾斜（c-plan.json 里的 tilt_mrad）。理由：oracle_tip 插入时管轴相对孔轴的偏差恰好就是这个量，它决定卡不卡阻。"相对运输开始的变化"（6c6dd986）不含抓取那一刻的误差，会低估实际偏差。6c6dd986 那个量另列一栏只报告，便于和以往数字对照。17 mrad 的容限对照用前者。

### 三、运行脚本 hp_c_align.sh
- 只用 cuda:1、并发 3、每次 timeout 2700、RETRIES=0 且用 grep 核实只改了一处、到点只杀本层路径的进程、守卫拒绝 sealed/test/dev/sweep 路径、跑完做 replay_check 和巡检、不出结论 ✔。
- 要改两处：
  1. **上限前后不一致**：脚本第 15、35 行是 14 h（DEADLINE_S 50400，引 main 33980dd 修订），第 81 行注释和说明.md 第 4 节、给我的消息里仍写 10 h。按 33980dd 统一改成 14 h。
  2. **不完整的配对怎么算要写死**：到点停时，可能有一两对只跑了一臂。请在说明里写明：不完整的配对不进 McNemar，列进 not-run，结论按实际完成的对数和对应漏判率写。这条最好也进预登记追加（判据不变，只是缺失处理）。
- 另：believed_hand_to_tube 应等于 runner 构建时用的 nominal_grasp.json（sha 5bbcc17b）。请在 c_align_plan.py 里加一句断言，或在跑后核一次，写进说明。
- 上 HP 前用项目 .venv 重跑 run_tests.sh（说明里已写）✔；HP .venv 若没有 pytest，用 `python -m` 跑不了，就照实记录、改为直接调用测试函数，不装包。

### 四、开跑前的四个缺口（都会挡开跑）
1. **抽回合脚本和清单没人写**：要先写，组长在生成任何回合前提交 sha。建议 design 写、我审。
2. **0.20 mm 在 A–E 各族下的 stage 可能不存在**：先在 HP 只读核。不存在就要另建资产，这是额外的 Isaac 时间，要报组长另批，不挤进 14 h。
3. **种子撞了**：预登记的 20261216 与 gap sweep 的 seed 相同。按预登记"不复用已跑回合的种子"，必须改：换一个新种子（例如 20261217），并在抽回合脚本里对所有已有清单的 initial_pose_seed 显式去重，作为预登记追加，在生成任何回合之前封存。不能等抽完再看撞没撞。
4. **墙钟**：25 min 一回合时约 12.5 h，已在 14 h 内（33980dd）✔。

---
## 补记 1：追加 1（df896d40）：14 h、0.20 档资产、抽回合脚本 5c8430fa（上文不改）
### 抽回合脚本 make_c_align_cases.py（5c8430fa）—— 可
- 【代码核实】runner_case（make_system_groups_v4.py）只写摩擦（组 μ × 回合 friction_scale）、管质量、初始位姿种子、转子偏移和转角，**不带内径**，所以 25 个训练组都套 sw0200 的 stage（gap_sweep_v5.json：内径 22.31 mm，资产 v5sw-c0200），各组自己的摩擦和质量照旧 ✔。这和 gap sweep 的做法相同。
- 系统池只取 A–E 的 train 组；每族 6 个、组内按编号轮换；单一随机流；按 V5 分布抽转子和摩擦缩放、排除留出的转角 × 摩擦区；不按手中姿态或结果挑 ✔。--seed 必填、无默认 ✔；撞种子就停、不重抽、不写文件 ✔；拒绝覆盖 ✔。
- **种子查重范围**：主清单 train/val 加 --avoid。同意 diagnose 的更正：gap sweep 用的是另一个流，30 个回合和已有约 1000 个种子在 2³¹ 里撞上的概率约 1e-5，可以忽略。现有查重加 STOP 足够，不要求扩大（扩大到测试集条目反而要读测试清单，没必要）。建议修订 2 写明 --avoid 传哪几份清单（至少 gap-sweep main-open）。
- 小点：case 的 "family" 字段写的是 layer 名 "c_align"。请确认 runner 不按 family 字段选参数（gap sweep 也是这样写的话，写一句即可）。

### 运行脚本 e8d6b22f
- 14 h 已统一 ✔。not-run 清单已有 ✔。
- **我上次的另两处还没落实**：
  1. 不完整配对的处理（不进 McNemar、按实际对数报漏判率）：说明.md 只写了"最多 1–2 对不完整"，没写怎么算。这条属于判定规则，请 design 写进修订 2，一并封存；
  2. c_align_plan.py 里 believed_hand_to_tube 等于 nominal_grasp.json（5bbcc17b）的断言没加。加一句，或者跑后核一次并写进说明。
- 这两处补上即可。

### 0.20 档资产
- 已存在（HP 只读实测，v5sw-c0200 有 prepared.usda 和 photo-scene.usda），不需要另建 ✔。

---
## 补记 2：追加 2（4f86feca）复核 —— 可；更正我写错的 5bbcc17b（上文不改）
### 更正【实测，HP 只读】
- 我写的"nominal_grasp.json（sha 5bbcc17b）"是从 configs/labutopia/v5/system_groups_v5.json 的 runner 字段括号里抄的，当时没在 HP 上核。那个括号写在 "--nominal-grasp nominal_grasp.json" 之后，所指不明，**不能当成 nominal_grasp.json 的 sha。是我的错。**
- 实际核对：
  - V5 主层用的 runner：p-layer-v5main-20261213/source/insertion_probe_v5.py，sha 前 16 位 97614d12c6c8d2ad。和 diagnose 守卫里的期望值一致。
  - 它第 1339 行把标定写死成 NOMINAL_HAND_TO_TUBE，第 1341 行规划时用它，第 1354 行记成 believed_hand_to_tube。
  - 写死的矩阵逐位等于 p-layer-v4ext-20261211/bin/nominal_grasp.json 的 hand_to_tube（sha 前 16 位 9d88fda15a774b5a）。我对了首尾两个数 0.9999927163784671 和 0.1344039360424833，整行一致。
- 所以断言用 9d88fda1 这份文件是对的，runner 也就是用这份标定构建的。请把期望 sha 写成 9d88fda15a774b5a。

### 复核
- hp_c_align.sh（9ee12186）：14 h 统一；不完整配对写进文件头（不进 McNemar、不进成功率差、列 pairs.txt，按实际对数报漏判率），与修订 10.11 一致 ✔。
- c_align_plan.py（59149e20）：--nominal-grasp 断言，差 > 1e-12 记"未规划"、不写计划；单测 14 passed ✔。"未规划"的回合按 10.4 算执行失败、不进配对数，请在说明里写一句。
- make_c_align_cases.py（a2090146）：种子写死并当场校验推导；撞了就丢弃、同一流补抽、记进 meta.discarded；REFUSE 只管输出和池，--avoid 只拒 sealed ✔。
- 两个待定：
  1. E5 的 e5lat、e5r5 要不要进查重：由 design 定。我的意见是都放进去，只多读种子，没有坏处。
  2. "连元数据也不读"：V5 主清单的 episodes.json 是回合清单，不是封存层的数据或结果。按 split 在内存里过滤掉测试条目，我认为可以接受，gap sweep 的生成器也这么做。最终由组长定。

---
## 补记 3：组长两点（上文不改）
- **标定 sha 出入**：见补记 2【实测，HP 只读】。V5 主层 runner insertion_probe_v5.py（97614d12c6c8d2ad）第 1339 行写死的 NOMINAL_HAND_TO_TUBE，第 1341 行规划用的就是它，和 p-layer-v4ext-20261211/bin/nominal_grasp.json（9d88fda15a774b5a）逐位相同。5bbcc17b 是我误抄，作废。V5 的 runner 不在运行时加载 nominal_grasp.json，标定是构建时写进代码的，所以"实际加载路径"就是 runner 里的这一行。
- **脚本不输出 test 条目**【代码核实，a2090146】：
  - V5 主清单只在 used_seeds 里按 split ∈ {train, validation} 取种子，测试条目在内存里就丢了；
  - 系统池只取 split == train 的组；
  - 输出只有新抽的 cases、runlist、episodes.json（新回合加 meta）、sha256.txt。meta 里只有各来源的名字、种子个数，以及被丢弃的新抽种子，没有任何 test 条目的内容。
  - --avoid 只拒 sealed，传入的 V5 dev、gap-sweep open 都不是测试层 ✔。
- 结论：**可，审过，可以生成清单**（组长批）。生成后 design 按 10.1–10.3、10.7 核清单，sha 交我看一眼再提交。

---
## 补记 4：追加 3（46344aa1）、抽回合脚本 3dff0a61 —— 可（上文不改）
- 5bbcc17b 是 V5 小测第一版 runner 的 sha（system_groups_v5.json 第 6 行、V5 预注册第 260 行），不是标定文件的。我把它误认成了标定文件的 sha，补记 2、3 的结论不变：标定 = v4ext nominal_grasp.json（9d88fda1）= v5main runner 第 1339 行。
- family 字段 "c_align" runner 不读 ✔。
- 3dff0a61 相对 a2090146：每个去重来源加记 sha（对读过的文件按序算）。V5 主清单的 sha 是整份文件的哈希，不含测试条目内容 ✔。其余规则不变。生成清单用 3dff0a61。

---
## 补记 5：drift 修正 e9f95c90、C 回合清单（追加 5）—— 都可（上文不改）
- drift() 改用 arctan2(|叉积|, 点积) ✔，和 in_hand_error 同法。它只用于报告，不进计划、不进判定；HP 项目 .venv 14 passed。
- 清单【实测，本地拉回副本】：
  - sha 与追加 5 一致：runlist bf1373ba、episodes.json 34ea943f、sha256.txt d30b9e92；sha256 -c 全部通过；
  - 30 个回合，A–E 各 6 个；25 个组正好是各族全部 5 个 train 组。val 组（A-g04、C-g01、E-g05）和 test-system 组（B-g03、D-g05、E-g04）都没进；
  - 种子 2548737385 与 seed_text 一致；30 个种子互不相同；丢弃 0；
  - 套管全为 sw0200；friction_scale 0.568–0.988，在 V5 训练范围内；
  - 回合内容里没有任何 test、sealed 字样；
  - 去重来源 14 份按组长和 design 的决定，含 e5lat、e5r5，每份记了 sha。
- 结论：**可，清单可提交。**

---
## 补记 6：expected.sha256（9b7aee56）和 hp_c_align.sh 1d97f701 —— 可（上文不改）
- 【实测】逐行对照本地文件，8 行全部一致：
  - hp_c_align.sh 1d97f701；oracle_tip.py 57e566a2；c_align_plan.py e9f95c90；make_c_align_cases.py 3dff0a61；test_c_oracle_tip.py b3c3a588；run_tests.sh 41588a9c；
  - ../cases-in/sha256.txt d30b9e92（= 已审清单）；
  - nominal_grasp.json 全长 9d88fda1…dff6，路径为 v4ext/bin，和脚本第 39、121 行（X=p-layer-v4ext-20261211，--nominal-grasp $X/bin/nominal_grasp.json）一致。
- 三处改动 ✔：
  - 第 121 行在 bin/scripts/fork_repair 下运行 c_align_plan.py；
  - 第 50 行 PYTHONDONTWRITEBYTECODE=1；
  - 第 51–52 行先核 expected.sha256，再按 cases-in/sha256.txt 逐文件核。
  - bash -n 通过。
- plan.py 不在 bin 清单里：C 只用 c_align_plan.py，不用 plan.py ✔。
