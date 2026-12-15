# C2 轻重管配对试验

2026-12-15 22:01:47（上海）在 HP 启动，限 24 对开发仿真。判据见 [封存方案](protocol.md)。使用固定的 V5-A 布局。候选验算、先验反转和实际插入收益均需另行验证。

## 检查进度

在 Windows PowerShell 中运行以下命令。脚本只读，核对封存文件、进程、回合和配对数。任务正常退出并且校验通过后才显示两项判据的结果。

```powershell
ssh.exe hp-workstation "bash /home/yxy/data/projects/rch-pfn/logs/mainline/c2mass-20261215/scripts/c2pilot/status.sh"
```

HP 上的调度与评分目录为 `/home/yxy/data/projects/rch-pfn/logs/mainline/c2mass-20261215`，下称 T。仿真目录为 `/home/yxy/data/projects/labutopia-20261021/artifacts/p-layer-v5-c2mass-20261215`，下称 L。

- T 保留 `job.log`、`job.pid`、`exit.log` 和完成后生成的 `outputs.sha256`。L 保留 `status.log`、每个回合的原始轨迹和重试记录。只有全部有效时才写入 `measurements.json` 和 `pilot-result.json`。
- 六路并发，和 C4 共用仿真器启动锁。单回合启动停滞阈值 300 秒，无输出最多再跑两次。整批仿真超时 7 小时，随后评分限时 30 分钟。无输出、校验失败或程序异常均须先查日志，不能按未达科学门槛处理。
- 不要重跑现有层。独立复核用 HP 的 `.venv/bin/python`，Python 3.12.3、NumPy 2.5.4、pytest 9.1.1。使用项目根目录下的 `python -m pytest -q tests/test_c2_mass.py` 检查生成、隔离、截断、分组交叉验证和判定。

## 封存文件

`pilot.json` 为 48 个有序输入的副本。`inputs.sha256` 中的路径相对于 L。`SHA256SUMS` 中的路径相对于 T，其中 `protocol.md` 在本仓库的本目录，其余文件在仓库根目录下。`seal.sha256` 记录两份清单的摘要。只读状态脚本在启动后增加，不参与实验。可从本目录执行以下命令复核本地副本。

```bash
sha256sum -c seal.sha256
sed 's|  scripts/|  ../../../scripts/|;s|  tests/|  ../../../tests/|' SHA256SUMS | sha256sum -c -
grep '  pilot.json$' inputs.sha256 | sha256sum -c -
```
