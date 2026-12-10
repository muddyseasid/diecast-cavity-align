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
- **`shot_ledger`**：射次级入账台账，每行对应一条进入归约器的有效读数（`ledger_id` 自增、`(batch_key, shot_id, zone_id, channel_id)` 唯一、`shot_id`/`rule_version`/`status` 索引），保存与归约器一致的 24 位定点贡献 `q_flux/q_temp_c/q_flow_lpm`、规范序 `seq` 与 `status`（`posted`/`withdrawn`）及撤回键。**只有存在 `posted` 台账行的射次才可撤回**；掩码、水位截断或未来栅栏隔离的读数不入账、不可撤。
- **`batch_accumulator_snapshots`**：每批次提交时的逐热区 24 位定点累加器快照（`batch_key` 主键、`rule_version`、`accumulators_json`），撤回时按射次精确扣减后与其余批次以可结合合并重建全局状态，撤回开销为 O(B·Z)，进程内存仍只持有按区数 Z 缩放的累加器。
- **`shot_withdrawals`**：射次撤回收据（`withdraw_key` 主键、`(rule_version, shot_id)` 唯一、`shot_id/batch_key/rule_version/reason/revision/state_digest/withdrawn_rows/created_at_ms`），支撑重试幂等与“一射一撤、不重复扣减”。
- **`cavity_checkpoints`**：存储按 `(rule_version, revision)` 唯一约束的检查点快照（`zone_summary_json`、`flow_state_json`、`state_digest`、`is_superseded`），用于乐观锁校验与版次回滚恢复；射次撤回同样追加一个修订号检查点。
- **`audit_events`**：按序记录规则注册、批次提交、批次撤回、**射次撤回（`SHOT_WITHDRAWN`）**与版次回滚事件。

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

### 3.7 `POST /api/v1/diecast/withdraw`（坏射次撤回）

主路径 `POST /api/v1/diecast/withdraw`；等价别名 `POST /api/v1/diecast/retract`、`POST /api/v1/diecast/shots/withdraw`、`POST /api/v1/diecast/shots/retract`（同一处理器与契约）。

请求体：

```json
{
  "shot_id": "shot-0001",
  "reason": "bad shot: cold shut / thermocouple outlier",
  "withdraw_key": "wd-20261210-0001",
  "expected_revision": 1,
  "batch_key": "hpdc-shift1-b001"
}
```

- `shot_id` 必填；`withdraw_key` 为客户端幂等键（亦接受 `idempotency_key` / `request_id`）；`expected_revision` 为可选乐观锁修订号；`batch_key` 为可选消歧。
- 仅 `shot_ledger` 中存在 `posted` 行的已入账射次可撤；撤回在单事务内完成：台账行置 `withdrawn`、扣减该射次的 24 位定点贡献、重算并写入修正后的批次累加器、追加新修订号检查点、写入 `shot_withdrawals` 与 `SHOT_WITHDRAWN` 审计。
- 修正语义为**剔除该射次后的整批反事实重放**：按提交顺序合并各批次修正累加器得到全局矩（均值/总体方差/SHA-256 摘要与“从未提交该坏射次”的整批严格一致），并逐批复放冷却梯度调度器（含样本权重归一、全局 L2 限幅、指数学习率衰减与流量上下限钳制），因此 `zone_summaries[*].variance_flux`、`digest` 与 `flow_state.zone_flows`（水阀开度）均与剔除坏射次的整批结果一致，而不是在旧开度上追加一次额外梯度步。
- `200 OK`：返回 `applied`、`idempotent_replay`、`revision`、`state_digest`、`withdrawn_rows`、`withdrawal` 收据、`zone_summaries`、`gate_report` 与修正后的 `flow_state`。
- **重试幂等、不重复扣减**：相同 `withdraw_key` 或同一 `(rule_version, shot_id)` 的重复请求返回原收据与当前状态（`idempotent_replay=true`、`applied=false`、修订号与摘要不变、审计仅一条 `SHOT_WITHDRAWN`）；同一 `withdraw_key` 绑定不同 `shot_id` 返回 `409 Conflict`。
- `404 Not Found`（`code="shot_not_posted"`）：射次从未入账（不存在，或仅来自被掩码/水位栅栏隔离的读数）。
- `409 Conflict`（`code="withdrawal_conflict"`）：`expected_revision` 过期（`OptimisticLockError`）、撤回目标版次已因并发/先前回滚不再是激活版次（`WithdrawalConflictError`）、幂等键负载冲突（`IdempotencyConflictError`）或规则版次不匹配。冲突时不修改任何活态状态与台账；随后到达的有效采样仍由 `POST /shots` 正常入账（迟到有效采样不丢失）。
- `400 Bad Request`：JSON 非法、缺少 `shot_id` 或修订号不可解析。

### 3.8 `GET /api/v1/diecast/audit?limit=30` 扩展

审计视图在既有字段外新增 `withdrawal_count`、`withdrawals`（撤回收据列表）与 `ledger`（`contribution_rows`、`posted_shot_count`、`withdrawn_shot_count`），供核对撤回台账。

## 4. CLI 命令规范

- `python3 -m diecast_cavity_align.cli demo [--db PATH]`：执行合成压铸采样全链路并输出结构化诊断 JSON。
- `python3 -m diecast_cavity_align.cli bench [--items N] [--batches B] [--scaling-check]`：输出吞吐、P95 批时延与 `tracemalloc` 峰值内存。
- `python3 -m diecast_cavity_align.cli fault-replay [--shots N] [--seed S]`（别名 `fuzz`）：执行 6 组数值等价对拍与乐观锁/回滚/撤回/射次撤回端到端故障演练（报告含 `shot_withdrawal_exact`）。
- `python3 -m diecast_cavity_align.cli withdraw --shot-id ID [--db PATH] [--batch-key K] [--reason R] [--withdraw-key K] [--expected-revision N]`：对文件库或内存库执行射次撤回并输出与 HTTP 同构的收据 JSON；重复调用退出码仍为 0 且标记 `idempotent_replay`，目标不存在时退出码 1 并返回结构化错误。
- `python3 -m diecast_cavity_align.cli serve [--host H] [--port P] [--db PATH]`：启动多线程 HTTP 服务。

## 5. Phase-2 扩展契约草案

- **混合微批打包接口**：在 `POST /api/v1/diecast/shots` 请求体预留可选字段 `packing_mode: "uniform" | "ragged_masked"`。
- **金丝雀影子评估接口**：在 `GET /api/v1/diecast/checkpoint` 预留可选查询参数 `?shadow_version=<ver>` 用于对比主/影子风险报告。
- **增量对账快照接口**：预留 `GET /api/v1/diecast/audit?since_watermark_ms=<ts>` 增量水位过滤契约。
