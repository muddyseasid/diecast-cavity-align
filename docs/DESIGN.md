# 系统架构与数值对齐设计 (`DESIGN.md`)

## 1. 业务背景与工程目标

高压铝合金压铸生产线上，定模、动模、滑块与浇道周边埋设多组热电偶与水冷流量计。由于多条 PLC 采集分片网络抖动、空模预热、喷涂清洗以及离线重算批大小差异，朴素的浮点流式聚合常出现以下失真：

- 不同批切分、乱序到达或分片并行归约后均值与方差产生显著数值漂移；
- 空模、清洗、填充占位和缺失哨兵值混入有效压射统计，拉偏模温均值；
- 高基线热流密度（例如叠加偏置后的传感器读数）直接计算二阶矩导致有效数字抵消；
- 晚到或时钟超前的采样越界进入当前统计窗口，造成时间线泄漏；
- 微批梯度累积若在归一化前提前裁剪范数，导致不同切批步长更新不等价；
- 标定版次切换或回滚时，未清理的旧缓冲与残余分片污染新规则状态。

本工程通过纯 Python 3.11 标准库实现一套确定性数值对齐管线，确保逐条、微批、合批、乱序、多分片及带掩码运行结果保持一致。

## 2. 模块依赖 DAG

七个独立业务子包位于 `src/diecast_cavity_align/`，严格维持单向无环依赖，跨模块仅允许导入公开契约（`models.py`、`service.py`、`__init__.py`）：

```text
Level 0:  shot_cycle_loader          diecast_ckpt_db
                 |                          |
Level 1:  cavity_flux_norm                  |
                 |                          |
Level 2:  die_zone_reducer                  |
               /    \                       |
Level 3: cooling_grad_sched  coldshut_drift_gate
               \        |       /           |
Level 4:       cavity_replay_bench <--------+
                        |
Top:                engine.py -> cli.py / http_api.py
```

## 3. 核心数值不变量设计

### 3.1 因果时间水位与掩码零贡献隔离 (`shot_cycle_loader`, `cavity_flux_norm`)

- 所有原始读数按 `(event_ts_ms, shot_id, zone_id, channel_id, shard_id)` 规范序重排后去重，保证任意分片到达顺序对应同一去重决策。
- 严格执行 `event_ts_ms <= watermark_ts_ms` 因果边界；超前样本统一归入 `future_fenced`，绝不参与当前窗口的均值、方差与梯度计算。
- `dry_cycle`、`die_wash`、`warmup_pad`、`missing_sentinel`、非有限浮点及超物理量程哨兵值被隔离至 `masked_out`，在归一化阶段输出 `active_mask=False`、`z_score=0.0`，对有效计数与二阶矩贡献恒为零。

### 3.2 高基线热流中心化与零方差保护 (`cavity_flux_norm`)

- 针对高偏置热流样本，在 34 位精度 `Decimal` 上下文内以同区规范最小值作为平移锚点，先计算相对锚点偏移再求中心化二阶矩，避免直接平方差引起的精度塌缩。
- 当型腔有效样本数为 0 时标记 `is_empty_zone=True`；当方差不大于 `variance_eps` 时标记 `is_zero_variance=True` 并返回有界 `z_score=0.0`，杜绝除零与 `NaN` 传播。

### 3.3 24 位定点 `Decimal` 精确分片归约与撤回 (`die_zone_reducer`)

- 每条有效读数在 56 位高精度上下文中量化为 24 位固定小数（`ROUND_HALF_EVEN`），再以共享最小锚点执行精确代数平移合并：
  - 若累加器 `(n, a, S1, S2)` 平移至新锚点 `a'`，令 `d = a - a'`，则 `S1' = S1 + n*d`，`S2' = S2 + 2*d*S1 + n*d^2`。
- 该运算满足精确交换律与结合律，使逐条流式、任意不等长微批、全量合批、随机乱序及多分片 Map-Reduce 产出完全一致的均值、方差与 SHA-256 状态摘要。
- 迟到或故障样本撤回直接扣除对应 24 位定点贡献，摘要基于最终规范矩生成，撤回后状态与从未写入该样本的基线严格一致。

### 3.4 切批不变冷却梯度累积与版次隔离 (`cooling_grad_sched`)

- 各微批按有效样本权重 `count` 累加线性热流/模温梯度（`Decimal` 40 位精度），在 `apply_accumulated_step` 时先按总样本权重归一化，再执行全局 L2 范数限幅与指数学习率衰减，确保 4 个微批累积与 1 个合批步进结果一致。
- 切换或回滚标定版次时显式清空未提交梯度缓冲并重置步号，阻断跨版次梯度泄漏。

### 3.5 防上下溢冷隔门控与离群通道隔离 (`coldshut_drift_gate`)

- 区域风险权重计算采用最大值平移后的指数归一化，概率映射采用分段稳定逻辑斯蒂变换，面对 `+1200` 或 `-1500` 等极端风险 logit 均保持有限值且权重和为 `1.0`。
- 基于跨区中位数与 MAD 尺度识别漂移超过 `drift_sigma_limit` 或极端偏离目标热流的传感器通道，将其标记为 `isolated_outlier` 并移出健康权重池。

### 3.6 SQLite WAL 乐观锁与跨模块规则版次传播 (`diecast_ckpt_db`, `engine.py`)

- 持久化层启用 `WAL`、`FOREIGN KEYS` 与 `BEGIN IMMEDIATE` 写事务。
- 每次提交校验当前激活版次及 `expected_revision`，并发过期写立即抛出 `OptimisticLockError` 并回滚内存快照；同键同摘要重放返回 `idempotent_replay=True`，同键异摘要拒绝提交。
- `rollback_rule_version` 在单事务内切换激活版次、标记新版次提交为 `superseded`，并同步通知 `cavity_flux_norm`、`die_zone_reducer`、`cooling_grad_sched` 与 `coldshut_drift_gate` 恢复目标版次检查点。

### 3.7 有界 O(N) 流式内存控制 (`cavity_replay_bench`)

- 归约器与调度器仅维护按型腔区数 `Z` 缩放的常量累加器，不保留历史全量样本列表。`benchmark_memory_scaling` 通过 `tracemalloc` 验证 `N` 与 `2N` 规模下峰值内存呈有界线性/近常量增长。

## 4. Phase-2 演进预留挂点

1. **动态混合微批打包对齐（Mixed Micro-Batch Packing）**：在 `shot_cycle_loader` 预留 `channel_group_id` 扩展位，后续支持单次提交混装多套模具变长热电偶序列并按掩码边界分槽归约。
2. **双版次金丝雀影子评估（Canary Dual-Version Shadowing）**：在 `engine.py` 扩展只读影子版次管线，对新标定规则并行运行 `coldshut_drift_gate` 评估而不推进主表 `cavity_checkpoints` 修订号。
3. **离群分片自适应降权与增量对账快照（Adaptive Outlier Downweighting）**：在 `die_zone_reducer` 与 `coldshut_drift_gate` 之间增加连续漂移衰减因子接口，结合 `diecast_ckpt_db` 支持按水位区间导出增量对账快照。
