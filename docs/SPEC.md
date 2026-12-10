# 数据契约、持久化表结构与接口规范 (`SPEC.md`)

## 1. 核心数据对象契约

### 1.1 `CavityReading` (`shot_cycle_loader.models`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `shot_id` | `str` | 压射模次唯一标识 |
| `event_ts_ms` | `int` | 模具采样事件时间戳（毫秒） |
| `ingest_ts_ms` | `int` | 分片接入时间戳（毫秒） |
| `shard_id` | `str` | 采集分片编号 |
| `zone_id` | `str` | 模具冷却热区编号（如 `zone-fixed-gate`） |
| `channel_id` | `str` | 热电偶通道编号 |
| `cavity_role` | `CavityRole` | 区域类型：`fixed_half` / `moving_half` / `slide_core` / `gate_runner` |
| `flux_kw_m2` | `float` | 型腔表面热流密度（kW/m^2） |
| `mold_temp_c` | `float` | 模具表面温度（摄氏度） |
| `coolant_flow_lpm` | `float` | 对应冷却回路水流量（L/min） |
| `flag` | `ShotFlags` | 模次状态：`normal` / `dry_cycle` / `die_wash` / `warmup_pad` / `missing_sentinel` |
| `rule_version` | `str` | 关联的标定规则版次 |

### 1.2 `ZoneThermalSummary` (`die_zone_reducer.models`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `zone_id` | `str` | 冷却热区编号 |
| `rule_version` | `str` | 标定规则版次 |
| `count` | `int` | 有效压射样本数 |
| `mean_flux` | `float` | 精确归约热流均值 |
| `variance_flux` | `float` | 精确归约热流总体方差 |
| `std_flux` | `float` | 热流标准差 |
| `mean_temp_c` | `float` | 模温均值 |
| `mean_flow_lpm` | `float` | 冷却水流量均值 |
| `energy_balance_index` | `float` | 相对目标热流的归一化平衡指数 |
| `digest` | `str` | 基于 18 位定点矩生成的 SHA-256 摘要 |

## 2. SQLite WAL 表结构 (`diecast_ckpt_db`)

数据库启用 `PRAGMA foreign_keys = ON`、`PRAGMA busy_timeout = 5000`，文件库启用 `PRAGMA journal_mode = WAL`。

- **`die_rule_versions`**：存储标定规则版本参数（`version` 主键、`target_flux_kw_m2`、`target_temp_c`、`max_grad_norm`、`drift_sigma_limit`、`max_z_clip`、`is_active`、`created_at_ms`、`note`）。
- **`shot_commits`**：记录批次提交台账（`batch_key` 主键、`rule_version`、`watermark_ts_ms`、`shot_count`、`status`、`state_digest`、`payload_digest`、`committed_at_ms`），支撑幂等重放与迟到撤回。
- **`cavity_checkpoints`**：存储按 `(rule_version, revision)` 唯一约束的检查点快照（`zone_summary_json`、`flow_state_json`、`state_digest`、`is_superseded`），用于乐观锁校验与版次回滚恢复。
- **`audit_events`**：按序记录规则注册、批次提交、批次撤回与版次回滚事件。

## 3. HTTP 接口契约

服务默认监听 `0.0.0.0:8000`（容器映射宿主机 `18456`），响应统一采用 `application/json; charset=utf-8`。

### 3.1 `GET /healthz`

返回 `200 OK`：

```json
{"active_rule_version": "v1", "service": "diecast-cavity-align", "status": "ok"}
```

### 3.2 `GET /routes`

返回 `200 OK`，包含全部已注册方法、路径与说明列表。

### 3.3 `POST /api/v1/diecast/shots`

请求体：

```json
{
  "batch_key": "hpdc-shift1-b001",
  "watermark_ts_ms": 1700000000500,
  "expected_revision": 0,
  "readings": [
    {
      "shot_id": "shot-0001",
      "event_ts_ms": 1700000000100,
      "shard_id": "shard-a",
      "zone_id": "zone-fixed-gate",
      "channel_id": "tc-01",
      "cavity_role": "gate_runner",
      "flux_kw_m2": 188.5,
      "mold_temp_c": 238.0,
      "coolant_flow_lpm": 19.5
    }
  ]
}
```

- `200 OK`：返回接受/掩码/截断计数、最新 `revision`、`state_digest`、`overall_action`、`zone_summaries`、`gate_report` 与 `flow_state`。
- `400 Bad Request`：JSON 解析失败或缺少必要字段。
- `409 Conflict`：乐观锁修订号冲突或幂等键负载摘要不一致。

### 3.4 `GET /api/v1/diecast/checkpoint`

返回 `200 OK`，包含 `active_rule`、`revision`、`watermark_ts_ms`、`state_digest`、`zone_summaries` 与 `flow_state`。

### 3.5 `GET /api/v1/diecast/audit?limit=30`

返回 `200 OK`，包含 `active_rule_version`、`rule_versions`、`commit_count`、`commits` 与 `audit_events`。

### 3.6 `POST /api/v1/diecast/rollback`

请求体：`{"target_version": "v1", "reason": "revert canary calibration"}`

- `200 OK`：返回 `from_version`、`to_version`、`restored_revision`、`invalidated_batches`、`restored_digest` 与 `current_state_digest`。
- `404 Not Found`：目标规则版次不存在。

## 4. CLI 命令规范

- `python3 -m diecast_cavity_align.cli demo [--db PATH]`：执行合成压铸采样全链路并输出结构化诊断 JSON。
- `python3 -m diecast_cavity_align.cli bench [--items N] [--batches B] [--scaling-check]`：输出吞吐、P95 批时延与 `tracemalloc` 峰值内存。
- `python3 -m diecast_cavity_align.cli fault-replay [--shots N] [--seed S]`（别名 `fuzz`）：执行 6 组数值等价对拍与乐观锁/回滚/撤回故障演练。
- `python3 -m diecast_cavity_align.cli serve [--host H] [--port P] [--db PATH]`：启动多线程 HTTP 服务。

## 5. Phase-2 扩展契约草案

- **混合微批打包接口**：在 `POST /api/v1/diecast/shots` 请求体预留可选字段 `packing_mode: "uniform" | "ragged_masked"`。
- **金丝雀影子评估接口**：在 `GET /api/v1/diecast/checkpoint` 预留可选查询参数 `?shadow_version=<ver>` 用于对比主/影子风险报告。
- **增量对账快照接口**：预留 `GET /api/v1/diecast/audit?since_watermark_ms=<ts>` 增量水位过滤契约。
