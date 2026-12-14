# C 复放核对：字段 → 类别表（diagnose 2026-12-14；按口径补记 5f8b5167 第 3 节第 2 步；只看字段名，不附任何数值）
来源【实测，HP 只读、在内存里算】：
- 扫了 v5-c-fam-a-g01-c01（第一遍）和 v5-c-fam-a-g01-c01-ins-oracle-tip（复放）的 model-observations.jsonl，截到 action_start.time_s ≥ insert_start（28.75 s）为止，各 14282 行；
- 用 replay_check.leaves() 取所有数值叶子，把数组下标合并成 []。两边都是同样的 20 个字段名，字段集合相同。
- 第 0 行是 reset 事件，带 /time_s、/encoder_observation/*、/physics_step；第 1 行起都是 action 行，带 /physics_step、/action_start/*、/action_end/*。
- 只核了 g01-c01 这一对的字段名。其余 57 次复放的字段集合，在正式计算时逐对核（missing_fields = 0）。

## 1. model-observations.jsonl（按 2.3 的后缀规则机械归类）
| 字段 | 后缀 | 类别 | 在 2.2 里的用法 |
|---|---|---|---|
| /action_start/arm_joint_positions_rad[] | _rad | 位置：手臂关节，实测 | 判据：Σ\|Δq\| ≤ 1.0e-5 rad（t_d 窗口平均、插入前最后一步） |
| /action_end/arm_joint_positions_rad[] | _rad | 位置：手臂关节，实测 | 同上 |
| /encoder_observation/arm_joint_positions_rad[] | _rad | 位置：手臂关节，实测（只在第 0 行有） | 不落在两个判定时刻里，只报告 |
| /action_start/target_arm_joint_positions_rad[] | _rad | 位置：手臂关节，指令 | 判据：Σ\|Δq\| ≤ 1.0e-5 rad，和实测分开算 |
| /action_start/finger_joint_positions_m[] | _m | 位置：手指，实测 | 判据：每根手指 ≤ 1.0e-5 m |
| /action_end/finger_joint_positions_m[] | _m | 位置：手指，实测 | 同上 |
| /encoder_observation/finger_joint_positions_m[] | _m | 位置：手指，实测（只在第 0 行有） | 只报告 |
| /action_start/target_finger_joint_positions_m[] | _m | 位置：手指，指令 | **待核（问题 1）** |
| /action_start/arm_joint_velocities_rad_s[] | _rad_s | 速度 | 只报告最大差 |
| /action_end/arm_joint_velocities_rad_s[] | _rad_s | 速度 | 只报告 |
| /encoder_observation/arm_joint_velocities_rad_s[] | _rad_s | 速度 | 只报告 |
| /action_start/target_arm_joint_velocities_rad_s[] | _rad_s | 速度（指令） | 只报告 |
| /action_start/finger_joint_velocities_m_s[] | _m_s | 速度 | 只报告 |
| /action_end/finger_joint_velocities_m_s[] | _m_s | 速度 | 只报告 |
| /encoder_observation/finger_joint_velocities_m_s[] | _m_s | 速度 | 只报告 |
| /action_start/target_finger_joint_velocities_m_s[] | _m_s | 速度（指令） | 只报告 |
| /action_start/time_s | time_s | 时间 | 逐步 ≤ 1e-6 s（只核步对齐），也是截断用的时间 |
| /action_end/time_s | time_s | 时间 | 逐步 ≤ 1e-6 s |
| /time_s | time_s | 时间（只在第 0 行有，值为 -1.0） | 逐步 ≤ 1e-6 s |
| /physics_step | 无 | 其他（整数步号） | **待核（问题 3）** |
- 力和力矩字段：这份文件里**没有**。

## 2. motion.json 的管位姿键（2.2 前两行的来源）【实测，只核键】
- 第一遍和复放的 episode/motion.json 都有 actual_pose_samples_480hz（这一对分别是 20029 和 20221 条，覆盖整段回合）。每条的键：time_s、physics_step、phase、tube_position_world_m、tube_orientation_wxyz、hand_position_world_m、hand_orientation_wxyz、liner_contact_oracle、rotor_hole_geometry、strict_geometry_sample。
- 管尖位置的算法和 c_align_plan 取计划真值时相同：tube_position_world_m + R(tube_orientation_wxyz)·TIP_IN_TUBE，其中 TIP_IN_TUBE = [0,0,−0.126]；管轴是 R·ẑ。t_d 窗口平均也和计划相同（oracle_tip.true_hand_to_tube 同法，窗口 0.05 s）。
  - 问题 4：2.2 写的是"管在手中的位姿"，但列的字段是世界系的管尖位置和管轴。是直接比世界系的管尖和管轴，还是比手系下的管位姿（hand⁻¹·tube），请定。如果第一遍和复放的手位姿本身就有差，两种比法结果会不一样。
- 所以 2.2 的管位姿两行**可核**，不用记"未核"。

## 3. 请 design-2 核的四个问题
1. target_finger_joint_positions_m（指令手指位置）算不算判据？按后缀它是位置类，但 2.2 的表只写了 finger_joint_positions_m。我的建议：和手臂一样，"实测、指令分开算"，都 ≤ 1.0e-5 m。
2. 手臂实测位置有两个字段：action_start（这一步开始时）和 action_end（这一步结束时）。我的建议：两个都要满足；t_d 窗口按 action_start.time_s 落在 [t_d−0.05, t_d] 的行取平均。
3. physics_step 是整数步号。我的建议：要求逐步完全相等，当作步对齐检查，不设阈值；不相等就算步不对齐，判不过。
4. 管位姿是比世界系还是手系（见第 2 节）。
