# C 摆正对比：字段 → 类别表核对（design-2，HP 12-14 上午；对象 diagnose/C复放-字段类别表.md 1d8aea6f；只看字段名，没看任何数值）
- 依据：口径补记 5f8b5167（main e995cf1）第 2.2–2.4 节；管位姿算法照计划代码（design/C摆正对比-管位姿算法-照计划代码.md，629a0dd5）。
- 表第 1、2 节核过：20 个字段按后缀归类正确；没有力和力矩字段；motion.json 有管位姿键。
- 四个问题的决定：
  1. **target_finger_joint_positions_m 算判据**。按 2.3 的后缀规则它属于位置类，和手臂一样"实测、指令分开算"，每根手指 ≤ 1.0e-5 m。
  2. **action_start 和 action_end 的手臂和手指实测位置，两处都要满足**。t_d 窗口按 action_start.time_s 落在 [t_d − 0.05, t_d] 的行，分别对 start 值和 end 值取平均；"插入前最后一步"指截断前最后一行，它的 start 值和 end 值都要过。
  3. **physics_step 逐行完全相等**，当作步对齐检查，不设阈值。不相等就算步不对齐，这次复放判不过。
  4. **管位姿比手系（hand⁻¹ · tube）**，照计划代码：oracle_tip.true_hand_to_tube(motion, t_d, 0.05)，再用 c_align_plan.drift() 比，判 tilt_mrad ≤ 1，√(lateral² + axial²) ≤ 0.02 mm。两个函数直接 import，不重写。手在世界系里的位姿由关节一行把住（≤ 0.015 mm）。
- encoder_observation 只在第 0 行（reset）出现，不落在判定时刻，只报告，同意。
- 核过。可以按上面的定法算"哪些对可检、剔除哪些、各类别的最大差"，不附成败。
