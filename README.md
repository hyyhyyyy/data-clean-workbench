# Data-Clean Workbench（通用数据清洗工作台）

一个本地运行的数据清洗与人工复核工作台：对 LeRobot v3 格式的数据集做只读审计、客观 QC、接触表复核、keep 清单导出、干净副本重建（可选改写任务提示 / 转为 OpenPI 兼容格式）、硬校验和归档打包。仓库本身不包含任何个人路径、主机名、账号或特定数据集名称。

## 目录结构

```
workbench/
  config.py           配置加载、路径解析与目录配置持久化
  clean_ops.py        清洗流水线封装（7 步状态追踪、前置门禁、audit/qc/keep/rebuild/verify/pack）
  review_ops.py       复核目录 / provenance / 决策文件按数据集隔离
  server.py           复核页 + 清洗工作台 HTTP 服务
  static/clean_ui.html  清洗工作台前端页面（7 步进度条 / 清单）
scripts/
  audit_dataset.py            只读审计
  rebuild_clean_dataset.py    按 keep 清单重建干净副本（可选 --task-text / --format）
  convert_lerobot_v3_to_openpi_v21.py  通用 LeRobot v3 → OpenPI 兼容（LeRobot v2.0 布局）
  verify_clean_dataset.py     结构 / 数值 / 时序 / 视频解码硬校验（LeRobot v3）
  verify_openpi_compat.py     OpenPI 兼容 v2.0 布局硬校验
  build_review_ui.py          生成复核页
  generic_clean/generic_qc_assets.py  通用客观 QC + 接触表
  generic_clean/export_keep.py        决策 JSON → keep 清单
config/workbench.example.json  配置示例（真实配置不入库）
run.py                 启动入口
tests/                 单元测试
```

## 快速开始

1. 准备 Python 环境（需要 `numpy`、`pyarrow`、`pillow`、`av`，以及可用的 `LeRobot` / `torch`）。

2. 创建自己的配置（不要提交到 Git；也可以直接启动后在页面「目录配置」里编辑并保存）：

   ```bash
   mkdir -p ~/.config
   cp config/workbench.example.json ~/.config/data-clean-workbench.json
   # 编辑其中的 scan_dirs / output_dirs 为真实路径
   export CLEAN_WORKBENCH_CONFIG=~/.config/data-clean-workbench.json
   ```

   配置路径解析顺序：环境变量 `CLEAN_WORKBENCH_CONFIG` → 仓库内 `config/workbench.json`（已 gitignore）→ 默认值（无扫描/输出目录）。配置文件中的相对路径相对于配置文件所在目录解析，支持 `~` 和 `$ENV`。

3. 启动服务：

   ```bash
   python run.py --host 127.0.0.1 --port 8765
   ```

   - 清洗工作台：`http://127.0.0.1:8765/clean`
   - 复核页：`http://127.0.0.1:8765/`

4. 运行测试：

   ```bash
   python -m unittest discover -s tests -v
   ```

## 页面功能

### 目录配置（可自定义、多位置）

- **扫描目录**：每行一个，可配置多个位置，扫描其下一层包含 `meta/info.json` 的数据集目录。保存时校验目录必须存在。
- **输出目录**：每行一个，可配置多个位置；重建、校验、打包、改 task 时通过页面下拉框选择具体输出位置。目录不存在时会自动创建。
- **扫描位置筛选**：数据集列表可按扫描位置筛选，每张卡片显示来源扫描目录。
- 配置保存到当前运行的配置文件（`CLEAN_WORKBENCH_CONFIG` 或 `config/workbench.json`），不会写入仓库源码。

### 清洗流水线（7 步进度条，前置门禁）

页面顶部以 7 步进度条 / 清单展示每个数据集的完成状态（已完成 / 当前 / 锁定），只有前一步完成后才能进入下一步；后端 `_build_command` 也会校验同样的前置条件，不能绕过 UI 跳步。重新执行较早步骤会自动清空后续步骤的完成状态。

1. **① 只读审计** `audit`：检查 `meta/info.json` 与 parquet 实际行数/视频元数据，输出 `reports/raw_audit_<name>.json`。
2. **② QC 信号 + 素材** `qc`：生成通用客观 QC（时长离群、action 跳变、长静止）与接触表（最多 3 个相机），并生成复核页。
3. **③ 人工复核**：在复核页标记 KEEP / DROP / UNSURE（按钮或快捷键 `S`/`D`/`U`），回到工作台点击「标记人工复核完成」。
4. **④ 导出 keep 清单** `keep`：只剔除 DROP（DROP-only），生成带时间戳的 `keep_original_episode_ids_<dataset>_<YYYYMMDD_HHMMSS>.txt`。清单记录原始 episode ID，原生支持不连续的 episode 子集。
5. **⑤ 重建** `rebuild`：调用 `LeRobotDataset.create` 生成 `<所选输出目录>/<输出名>`，源数据集只读；要求过滤后至少 2 个 episode，且输出目录不能已存在。此步骤包含两个可选项：
   - **修改任务语言提示（可选）**：勾选后整库改写为单条英文任务提示（≤120 字符 ASCII）；不勾选保持原任务提示。多任务数据集需先统一为单任务。
   - **格式转换（可选）**：默认保持 LeRobot v3；可选择 **OpenPI 兼容（LeRobot v2.0 目录布局）**。选择后先重建到隐藏的 v3 临时目录，再转换为逐 episode parquet + 逐集逐相机 mp4 的目标目录，成功后删除临时目录。 
6. **⑥ 技术校验** `verify`：自动针对第⑤步产物格式选择校验脚本（LeRobot v3 用 `verify_clean_dataset.py`，OpenPI 兼容格式用 `verify_openpi_compat.py`），检查 episode/帧数、索引连续性、数值有限性、时序、任务索引与采样视频解码等。
7. **⑦ 打包（可选）** `pack`：生成 `<archive_dir>/<name>.tar.zst` 与同目录 `.sha256` 文件。

> 兼容说明：旧的「任务语言提示」独立另存接口 `/api/clean/set_task` 仍保留，但新流程推荐在第⑤步重建时直接勾选改写，避免额外副本。

## 运行时文件

默认位于仓库内 `runtime/`（已 gitignore），包含：

- `manifests/`：provenance、决策文件、keep 清单、task 对照表、`pipeline_progress_<dataset>.json`（7 步完成状态）
- `reports/`：审计与校验报告
- `reviews/<dataset>/`：接触表、复核页、缓存 clips
- `archives/`：归档文件
- `logs/`：任务日志

可在配置中用 `state_root` 或分别用 `manifests_dir` / `reports_dir` / `reviews_dir` / `archive_dir` / `logs_dir` 覆盖到仓库之外。

## 配置字段

| 字段 | 说明 |
| --- | --- |
| `python` | 执行流水线脚本的解释器，空 = 当前解释器 |
| `work_root` | 任务运行工作目录，空 = 仓库根目录 |
| `state_root` | 运行时状态根目录，空 = `<repo>/runtime` |
| `scan_dirs` | 数据集扫描目录列表（多个） |
| `output_dirs` | 数据集输出目录列表（多个，可在页面选择） |
| `scan_ttl_s` | 扫描缓存 TTL（秒） |
| `scripts_dir` / `generic_scripts_dir` | 脚本目录覆盖（一般不需要改） |
| `viz_command` | 复核页可视化启动命令（数组，支持 `{episode}`、`{dataset}` 占位符；空 = 不启用） |
| `legacy_review_dirs` / `legacy_decisions` / `legacy_prov` | 可选的旧数据集路径映射（默认空） |

## HTTP API（摘要）

- `GET /clean`：清洗工作台页面
- `GET /`：当前选中数据集的复核页
- `GET /api/clean/status`：环境探测、生效配置、数据集列表、7 步进度状态、可用格式、任务状态
- `POST /api/clean/config`：`{"scan_dirs": [...], "output_dirs": [...]}` 保存目录配置并重新扫描
- `POST /api/clean/run`：`{"step": "audit|qc|keep|rebuild|verify|pack", "source": "...", "output_name": "...", "output_dir": "...", "keep_file": "...", "task_text": "...", "output_format": "lerobot_v3|openpi_v21"}`
- `POST /api/clean/review_done`：`{"source": "..."}` 标记第③步人工复核完成（需先完成第②步）
- `POST /api/clean/scan` / `POST /api/clean/stop`
- `POST /api/select_dataset`：切换复核页绑定的数据集
- `POST /api/decision`、`/api/decisions_bulk`、`/api/reset`：复核决策
- `POST /api/rebuild`：按当前决策重建并校验（支持 `output_name`、`output_dir`）
- `POST /api/launch_viz`：按配置的 `viz_command` 启动可视化

## 说明与限制

- 同时只允许一个清洗任务运行；输出目录已存在时拒绝覆盖。
- 扫描只看每个扫描目录的下一层子目录；同名数据集出现在多个扫描位置时保留先扫描到的，并在警告中标出另一位置。
- 默认接触表最多展示 3 个相机；数据集需为 LeRobot v3（有 `meta/info.json`、`data/`、`meta/episodes/`）。
- OpenPI 兼容转换要求整库单一任务提示，输出为 LeRobot v2.0 目录布局；转换需要对视频重新编码，会比默认重建更耗时、多占磁盘（成功后临时 v3 目录会自动删除）。
- 重建大体积/多 episode 数据集可能耗时较长，建议先用小数据集或子集验证流程。
- 仓库不保存任何机器路径或用户信息；请勿提交 `config/workbench.json`、`runtime/` 或自定义配置。