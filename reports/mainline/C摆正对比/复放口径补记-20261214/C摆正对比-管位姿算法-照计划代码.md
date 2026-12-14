# C 摆正对比：管位姿判据的算法，照计划代码（design-2，HP 12-14 上午；组长要求"和计划取真值同法，以代码为准"）
- 口径：封存补记 5f8b5167（main e995cf1）第 2.2 节"管在手中的位姿"两行。
- 代码出处：diagnose/C-oracle-tip/scripts/fork_repair/ 下的 oracle_tip.py（sha 前 16 位 57e566a2cce3943e）和 c_align_plan.py（e9f95c9051249970，drift() 改过的那一版）。

## 照代码定的算法
1. **t_d**：用第一遍 c-plan 记录里的 decision_time_s。它由 c_align_plan.decision_time()（第 33–49 行）定：最后一次 probe_dwell 结束 + 0.5 s，必须落在最后一次 probe_retreat 之内、早于 insert_start_s。两次复放都用这同一个 t_d。
2. **管位姿真值**：oracle_tip.true_hand_to_tube(motion, t_d, window=0.05)（第 24–41 行），也就是计划里 plans_for() 第 78 行的调用。
   - 读 motion.json 的 actual_pose_samples_480hz，取 time_s 落在 [t_d − 0.05, t_d] 内的样本（容差 1e-9）。
   - 每个样本算**手到管的相对变换** inv(hand) · tube，**不是世界系**。
   - 平移取算术平均，旋转取 scipy 的 Rotation.mean()。
3. **比法**：c_align_plan.drift(A, B)（第 62–68 行）。A 是第一遍的变换，B 是复放的变换。
   - 管尖 = R · TIP_IN_TUBE + t，TIP_IN_TUBE = [0, 0, −0.126] m（oracle_tip.py 第 20 行，即 runner 的 TUBE_TIP_FROM_ORIGIN_M）；
   - 管轴 = R · [0, 0, 1]；
   - 夹角 = arctan2(|a × b|, a · b)，单位 mrad；
   - 管尖位移拆成垂直管轴（lateral_mm）和沿管轴（axial_mm）两个分量。
4. **判据**（阈值照封存口径）：
   - tilt_mrad ≤ 1；
   - 管尖位移 √(lateral² + axial²) ≤ 0.02 mm。
   - 拆开的两个分量也报告。

## 和封存文字的出入（以代码为准）
- 封存补记 2.2 表里写的是"世界系，仿真真值"。计划代码取的是**手到管的相对变换**（手坐标系里的管尖和管轴）。按组长"以代码为准"，判据改用手坐标系；世界系里手的位置和姿态，由同表的关节一行把住。
- 我 12-14 上午发给 diagnose 的消息里，写的是"对单位向量取平均再归一化"，作废；以 Rotation.mean() 为准。

## 字段表（diagnose/C复放-字段类别表.md，1d8aea6f）里四个细节的决定
原则：凡是和计划代码有关的，以代码为准；其余按物理意义定。
1. **指令手指位置（target_finger_joint_positions_m）算判据**，和实测分开算，每根手指 ≤ 1.0e-5 m。理由：按口径 2.3 的后缀规则它是位置类；指令不同，说明两次复放给夹爪的命令不同，抓取就可能不同。这和手臂"实测、指令分开算"同理。
2. **手臂和手指的实测位置，action_start 和 action_end 两处都要满足**。t_d 窗口按 action_start.time_s 落在 [t_d − 0.05, t_d] 的行，对 start 值和 end 值分别取平均；"插入前最后一步"是截断前最后一行，它的 start 值和 end 值都要过。理由：两处都是同一物理量在相邻时刻的读数，只取一处等于丢掉半步的信息；要求都过，也不多冒风险。
3. **physics_step 逐行完全相等**，不设阈值，作步对齐检查；不相等，这次复放判不过。理由：步号是整数，两边逐步对应的前提就是步号相同。
4. **管位姿比手系**（hand⁻¹ · tube），照计划代码，见上文（组长已同意，封存记录里由组长补一句）。
- encoder_observation 的三个字段只在第 0 行（reset）出现，不落在判定时刻，只报告。
- 表里没有力和力矩字段，"力只报告"一条用不上。
