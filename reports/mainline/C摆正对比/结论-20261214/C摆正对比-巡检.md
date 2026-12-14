# C 摆正对比：跑完后的只读巡检（diagnose，HP 2026-12-14 08:49–08:56；交 design-2，抄送组长）
全程只读：只用了 cat、grep、ps、nvidia-smi，以及一段 python 在内存里重算（不写文件）。C 的成功率和结果没有打开。

## 1. 等待脚本 wait.log【实测，原文摘录】
- `00:04:10 wait start pid=1979438 …`
- `00:04:10 hp_c_align.sh 1d97f7015466ede5, wait_then_run.sh 00dc8106d4af100c`
- `00:09:10 O2-s1 process gone: end = last write of its train.jsonl 2026-12-14T00:06:32+08:00`
- `00:14:11 check: … new cuda:0 V5 runs after end: V5-O3-s0@1797178181 V5-Bonly-s0@1797178201`
- `00:24:13 conditions met: exec hp_c_align.sh`
- 这一次 hp_c_align.sh 在构建 runner 时失败了（参数解析的问题，见说明.md 追加 10–11），没有起任何仿真。00:57 用修正版 cac6ca6f 手动重启（追加 12）。

## 2. run.log（重启后那一段）【实测，原文】
```
00:57:00 runner 6ae3a55a7dc78bec, 30 phase-1 cases
00:57:00 phase1 start (cuda:1 free 18173 MiB, 840 min left)
03:11:01 phase1 ended: 30 runs ended so far
{"planned": 29, "cases": 58, "not_planned": 1}
03:11:30 phase2 start (cuda:1 free 16283 MiB, 705 min left)
07:37:32 phase2 ended: 88 runs ended so far
07:37:32 runs ended: 88; nonzero exit: 1; not run: 0
replay check: 0/58 pairs identical before the insertion; max |diff| 0
07:38:55 replay check FAILED or did not pass: see …/replay-check.json
07:38:55 pairs: 29 complete, 1 incomplete (not in the test)
07:38:55   no process of this layer left
07:38:55 done (code 0). cuda:1 no longer used by this script.
```
- 用时：phase1 2 h 14 min，phase2 4 h 26 min，合计约 6 h 42 min，在 14 h 上限之内。

## 3. 各段退出码【实测】
- exit-codes.txt 共 88 行，**只有 1 行不是 0**：`v5-c-fam-a-g06-c05 exit=143 elapsed=305s outcome=no`。
- phase2 的 58 个回合全部是 exit=0；not-run.txt 是空的。
- 所以 ins-oracle、ins-oracle-tip 各有 29 条 exit=0，和查看会话数到的一致。

## 4. 缺的那 1 对：v5-c-fam-a-g06-c05【实测，原文】
- status.log：
  ```
  9:  2026-12-14T01:11:31+08:00 start v5-c-fam-a-g06-c05
  12: 2026-12-14T01:16:36+08:00 stall v5-c-fam-a-g06-c05 still starting after 300s, stopping it
  13: 2026-12-14T01:16:36+08:00 end v5-c-fam-a-g06-c05 exit=143 elapsed=305s outcome=no
  ```
- 原因：这是 phase1 的**名义回合**。Isaac 启动后 300 s 还停在 "starting" 阶段（physics-status.json 的 phase 是 "starting"）。层里的 startup_stall_s.txt 设的是 300，照抄 V5 的设置，所以 p_layer_run.sh 的启动卡死看门狗用 kill -TERM 停掉了它，退出码 143 = SIGTERM。
- episode.log 的最后一行是 Isaac 的 `[10.289s] app ready`，之后就没有任何仿真输出。
- C 这份 runner 副本按预注册设了 RETRIES=0，所以**不重试**。没有 outcome.json，c_align_plan 就把它记成 `{"case": "v5-c-fam-a-g06-c05", "problem": "first-half run has no outcome.json"}`，不生成计划，它的两个修复回合也就没有跑。
- 按预注册（说明.md 追加 4）：它算执行失败，不进 McNemar，按实际配对数报缺失率 **1/30**。
- 判断：这是基础设施问题（Isaac 启动卡住），和臂无关，发生在任何修复之前，两个臂一起缺。

## 5. 重放核对：这份结果无效（详见说明.md 追加 13）【代码核实 + 实测】
- replay_check.py 只认顶层的 `time_s` 来截断到 insert_start。可是这一版的 model-observations.jsonl，除了第 0 行（time_s=-1.0）以外，时间都写在 `action_start.time_s` 里。所以截断从来不会触发，比的是整段回合：原回合 20029 行，修复回合 20221 行，步数不等，直接判失败，也没算差值，于是显示 "max |diff| 0"。
- 诊断（在内存里算，不写文件）：把时间改从 action_start.time_s 取，其余照原脚本。
  - 58 对插入前**都是 14282 步、步数相同、没有缺字段**；
  - 但**没有一对的差值 ≤ 1e-6**：每对的最大差在 7.4e-6 到 1.09e-2 之间，最差的字段全是速度类（action_end 的 arm/finger joint velocities、action_start.target_arm_joint_velocities）。
  - 位置类字段有没有超阈值，这次没有单独拆开算。
- 严格照预注册的字面：要么这份核对无效、需要重新定口径，要么 58 对全部不过、C 一对都不能检验。按什么口径判，请 design-2 定，组长、reviewer 审；脚本里写着 "not to be loosened after seeing results"。
- 如果需要，我可以只读地把位置和速度分开、按字段类别列出最大差，供定口径参考。

## 6. 残留进程【实测】
- 没有 hp_c_align、p_layer_run.sh、runtime_enter.sh、wait_then_run 进程。
- 等待脚本在 00:24 exec 成 hp_c_align 后就退出了；cuda:1 上 C 已经释放。
- 我诊断时有一次 ssh 超时，留下自己的只读 python 进程（pid 2363759、2363760），已经 kill 掉，确认没有残留。

---
## 追加 1（reviewer 提醒；只追加）
- C 在 cuda:1 上跑的时间是 00:57–07:38。这段时间里，cuda:1 上同时还有规模曲线的训练在跑：V4S-twopass-n6-s0（02:05 起）、V4S-loop-n6-s0（05:47 起），另外还有 V5 的训练。
- 所以 05:47–07:38 这一段，C 和循环臂共用了 cuda:1。C 的仿真时长、包括那一次启动卡死，都是在这种负载下发生的。
- 只是如实记录，不影响配对的结构：同一对的两个臂在同一个负载环境里跑。
