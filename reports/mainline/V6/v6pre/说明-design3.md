# V6 预检运行包 v6pre（design3，HP 2026-12-13 15:24；未运行）

依据：design/V6-里程碑1-判据-第2版-追加2.md（cb955941）。预检**不作里程碑判定**；(c) 不过 → 不做 D1，报组长转 Kunyu（协调者 msg_a4ab279b）。

## 文件
| 文件 | 作用 |
|---|---|
| v6pre_config.json | 档位（sw0200/0300/0450/0550，退档 sw0200/0300/0550）、small、3 个重复、种子写死（1487061597 / 1822560064 / 1144797873，扫间隙同种子）、丁-uv 下探表（每孔 34 点）、时长估算 |
| make_v6pre_manifest.py | 生成 12 回合（--fallback 9 回合）清单；复用 make_gap_sweep_v5.sweep()（只读 import），核对种子和 e13，写 twin_episode_id；拒绝封存族、拒绝覆盖 |
| extract-v6pre.json | diagnose2 v6_force_extract.py 的配置：ws_oracle、every 5（96 Hz 取点不平均）、truth_min_steps 3、tube 0.055 kg、手质量 0、σ 0.1 N、种子同 noise_config、axis_from command、下探 + 停留为一段 |
| judge-v6pre.json / judge-v6pre-9.json | v6m1_judge.py 配置：norm、onset 50 ms、门槛 0.30 N、min_contacts 8、a 需 ≥11/12（9 回合 ≥8/9）、(b) ≤5% 且 ≥64 窗、free_width 步长 0.25、主判 0.20 对 0.55、真值差 0.70、c_min_per_level 3、d_min_rate 0.90、d_tol_s [−1/96, 0.10] |
| judge-v6pre-twin.json | G1/G2 用（孪生回合，min_contacts 4 只报告） |
| g_checks.py | mirror（独立按条文重算 (a)(b)(c)(d)）、cross（G2）、g1、g3、summarize（只打印过/不过） |
| test_g_checks.py | 离线单测（合成数据）；`python3 test_g_checks.py ../../diagnose/v6m1_judge.py` 在 Cage 上 6 项全过（HP 15:23 前后），含与 diagnose2 现版 judge（372e18b8）的 (a)(b) 一致性 |
| hp_v6pre_gates.sh | G1–G3，只用 CPU（CUDA_VISIBLE_DEVICES 置空），只读 main-open 孪生层；全过才写 gates/GATES_PASS |
| hp_v6pre.sh | 预检启动：查 GATES_PASS、bin 的 sha、HOLD_CUDA0（组长写，须含 "v6pre"）、GPU0 无计算进程、无 Isaac；建层、跑、等完、抽取、判定、只打印四项过/不过 |

## 组长操作顺序
1. 定稿 diagnose2 的 v6_force_extract.py、v6m1_judge.py（需含：(d) 检出率、c_min_per_level、every=5 取点；见追加2 第 G 节），提交，记 sha。
2. HP 上：`T=/home/yxy/data/projects/rch-pfn-team/design3/v6pre; mkdir -p $T/bin`，把本目录全部文件 + 两个 diagnose2 定稿脚本拷进 `$T/bin/`，`cd $T/bin && sha256sum * > expected.sha256`（先建好再算，expected.sha256 自身不在列表里：`sha256sum $(ls | grep -v expected.sha256) > expected.sha256`）。
3. `setsid nohup bash $T/bin/hp_v6pre_gates.sh >> $T/gates.log 2>&1 < /dev/null &`（CPU，约 5 分钟【估算】）。任一门槛不过：不占 cuda:0，报组长。
4. 门槛全过：组长停 cuda:0 上最新开的 V5 run（协调者 msg_ec0d0b4d 规则，先确认检查点可续训），写 `logs/mainline/v5/HOLD_CUDA0`（内容含 "v6pre"），然后
   `setsid nohup bash $T/bin/hp_v6pre.sh >> $T/run.log 2>&1 < /dev/null &`；退档时前面加 `V6PRE_FALLBACK=1`（门槛也要用 `V6PRE_LEVELS=0.2,0.3,0.55` 跑）。
5. 跑完 run.log 末尾只有四项过/不过；完整数据在 `$T/out/`（judge.json 是判定文件）。组长删 HOLD_CUDA0，V5 续训。

## 时长（追加2 A.1）
- 实测：V5 动作孪生回合仿真 40.7 s，22 路并行墙钟 779–797 s/回合，启动间隔约 45 s（main-open status.log）。
- 估算：丁-uv 每回合 68 次下探 × 1.85 s，回合仿真约 152 s → 墙钟约 49 分钟/回合。
- **12 回合 cuda:0 约 60 分钟**（错开启动约 8 分钟 + 49 分钟 + 建层收尾约 3 分钟）；9 回合约 58 分钟。CPU 抽取判定约 5–10 分钟。

## runner 需要记录的字段（现有 make_rotor_runner.py 已全部记录，不改 runner；HP 只读核过孪生回合 motion.json）
- actual_pose_samples_480hz[]：time_s、hand_position_world_m、tube_position_world_m、liner_contact_oracle（force_world_n、per_liner{A,B,C}=[次数, 法向合力]）、phase；
- probe.schedule[]：phase（probe_realign / probe_descend / probe_dwell / probe_retreat）、hole、touch、start_s、end_s；probe.touches_uv_m；
- perturbation.rotor.holes{A,B,C}：u_world、v_world、actual_mouth_world_m、mouth_offset_uv_m；
- hand_error.tip_error_uv_m（只给 G3，用孪生回合的）；
- case 的 radial_clearance_mm（标签）与 base_episode_id（清单里）。
- 预检层建好后 hp_v6pre.sh 不再读这些以外的字段；判定只读加噪声力数组和真值分箱（真值只定窗口）。

## 已知局限 / 未验证
- make_v6pre_manifest.py 和两个 hp 脚本只做了语法检查，没在 HP 上运行（按要求）。manifest 依赖 make_system_groups_v5.write()（HP 只读核过签名）。
- G3 用静态手中偏差，不含运动中的跟踪误差；tip_error_uv 的坐标系按"插入孔 C 的 u、v"理解（【判断】），同时报保守值。
- (d) 检出率：diagnose2 现版 judge 没有，未加之前由 g_checks 给出，并在摘要里注明来源。
- 两指夹持合力 10 Hz 低通的只报告项（追加2 B.7）未实现，不影响判定。
