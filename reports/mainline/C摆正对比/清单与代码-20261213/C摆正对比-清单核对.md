# C 摆正对比：回合清单核对（design-2，HP 时间 12-14 约 00:1x；只读本地副本，没碰 HP）
核对对象：diagnose/C-oracle-tip/hp-cases-in-20261213/cases-in/（说明.md 追加 5，f0dd1258）。依据：预登记 4c1e76c6（main 79b7634）第 10.1–10.3、10.7、10.11 节。

| 项目 | 预登记要求 | 核对结果 | 等级 |
|---|---|---|---|
| 文件完整 | — | sha256.txt 32 行，`sha256sum -c` 全部 OK；runlist bf1373ba、episodes.json 34ea943f、sha256.txt d30b9e92，与 diagnose 报的一致 | 实测 |
| 种子（10.1） | 2548737385，由 "rch-pfn C tip-vs-upright 6014eff" 的 SHA-256 前 8 位得出 | meta.seed = 2548737385，seed_text 一致，本地重算相符 | 实测 |
| 族分配（10.3、10.10） | A–E 每族 6 个，族内按编号轮换 | 每族 6 个；每族 5 个 train 组按编号依次各 1 个，第 6 个回到第 1 个组（例如 A：g01、g02、g03、g05、g06、g01）；共 25 个组 | 实测 |
| 套管 | 统一 0.20 mm，v5sw-c0200 stage | 30 个回合 radial_clearance_label_mm 都是 0.2，liner_family 都是 sw0200，runlist 每行的 stage 都是 v5sw-c0200/prepared.usda | 实测 |
| 族字段只是批名（10.11） | 运行器不靠族字段选参数 | case 文件里 family 一律是 "c_align"，摩擦、管质量、转子偏移和转角、initial_pose_seed 都直接写在 case 文件里。运行器那一侧由 diagnose 核 | 实测（case 文件部分） |
| case 指纹 | — | episodes.json 的 case_sha256 是对 case 内容的规范化哈希（键排序、紧凑格式），本地 30 个都相符；它不是文件字节的 sha，文件字节的 sha 在 sha256.txt 里 | 实测 |
| 种子不重复 | — | 30 个 initial_pose_seed 互不相同 | 实测 |
| 去重和补抽（10.2、10.7） | 比对已跑过的非封存回合，撞上的丢弃并补抽 | 14 个来源，抽 30 次，丢弃 0 个。来源包括 V5 train 和 val、v5aedev、v5dev、gap sweep main-open、fork-repair-e5、e5、e5lat、e5r5、e5pre 两层、v6pre-ding、gripsmoke 三层；名字里都没有 sealed 或 test。"撞了没有"这一项我没有逐个重算，靠 diagnose 脚本的比对结果 | 代码核实（diagnose），未独立复核 |
| 不按结果挑 | 不按手中姿态、不按任何结果挑 | meta 里没有任何按结果筛选的字段；discarded 为空 | 实测 |

## 需要组长判断的一点（不挡开跑，我的判断是不算违规）
- V5 train 和 val 的种子，是从 v5ae 主清单 data/system-groups-v5ae-20261213 里取的。这份主清单本身也列着 test 回合的元数据，脚本读入了整个文件，只用了 train 和 validation。
- 10.7 禁的是封存层（测试结果层、gap sweep 主封存层）。主清单是大家日常都在读的文件（我 12-13 算 s_max 也读过），不是封存层，C 也没用到其中的 test 条目。所以我判断这不违反 10.7。是否接受由组长定。

## 结论
清单符合预登记第 10.1–10.3、10.7、10.11 节的要求。可以开跑，前提是：组长批运行脚本（上限 14 h）、reviewer 复核 drift() 的改动（e9f95c90），以及 Kunyu 定开跑时段。
