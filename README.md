> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 压铸铝合金模具型腔热平衡微批分片聚合与数值对齐 (`diecast_cavity_align`)

面向高压铝合金压铸（HPDC）多通道型腔热电偶与水冷回路的纯 Python 3.11 标准库后端服务。系统针对逐条、微批、合批、乱序与多分片压射采样执行精确数值对齐归约，结合因果时间水位截断、高基线热流中心化缩放、冷却水流量梯度累积与冷隔风险裁决，并通过 SQLite WAL 事务检查点保证规则版次切换与回滚隔离。

## 本机纯 Python 快速验证与 CLI 探测

项目零第三方依赖，仅依赖 Python 3.11 标准库，可在本机直接运行全量单元测试与 CLI 诊断命令：

```bash
# 1. 运行全量单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 若本机已安装 pytest，也可直接执行
pytest -q

# 3. 运行压铸型腔热平衡合成流端到端演示
PYTHONPATH=src python3 -m diecast_cavity_align.cli demo

# 4. 执行多切批 / 乱序 / 分片 / 掩码 / 回滚等价对拍
PYTHONPATH=src python3 -m diecast_cavity_align.cli fault-replay --shots 64 --seed 9907

# 5. 运行流式吞吐、P95 时延与 O(N) 内存基线测试
PYTHONPATH=src python3 -m diecast_cavity_align.cli bench --items 600 --batches 20 --scaling-check
```

## 系统架构与七大独立业务模块

核心包位于 `src/diecast_cavity_align/`，采用严格单向无环依赖（DAG），跨模块仅通过公开契约文件 `models.py` 与服务入口 `service.py` 交互：

| 独立子包 | 核心职责 |
| --- | --- |
| `shot_cycle_loader` | 压射模次型腔热电偶分片接入、因果时间水位截断、空模/清洗/填充掩码剥离与规范序排序 |
| `cavity_flux_norm` | 高基线模具热流密度锚点中心化缩放、零方差与空型腔通道防除零保护、版次裁剪边界 |
| `die_zone_reducer` | 定动模多冷却回路 24 位定点 `Decimal` 分片归约、逐条/微批/合批/乱序/分片精确合并与迟到模次撤回 |
| `cooling_grad_sched` | 模温机水冷流量梯度微批累积、全局 L2 范数限幅、指数学习率衰减与规则版次切换缓冲清理 |
| `coldshut_drift_gate` | 冷隔/缩孔异常热区漂移检测、极端风险分防上下溢权重归一与离群热电偶通道隔离 |
| `diecast_ckpt_db` | SQLite WAL 标定库（`die_rule_versions`、`shot_commits`、`cavity_checkpoints`、`audit_events`）、`BEGIN IMMEDIATE` 乐观锁、幂等重放与回滚隔离 |
| `cavity_replay_bench` | 多切批/乱序/掩码/撤回等价对拍器与 `tracemalloc` O(N) 时延及内存伸缩基线 |

顶层 `engine.py` 负责串联上述模块并将当前激活标定规则版次同步至归一化、分片归约、冷却梯度调度与冷隔裁决门控。

## HTTP 诊断与控制接口

启动本机纯 Python HTTP 服务：

```bash
PYTHONPATH=src python3 -m diecast_cavity_align.cli serve --host 127.0.0.1 --port 8000
```

已注册路由（前缀 `/api/v1/diecast/`）：

- `GET /healthz`：存活探针与当前激活规则版次
- `GET /routes`：列出全部已注册路由清单
- `POST /api/v1/diecast/shots`：提交压射热电偶采样批，执行水位过滤、掩码剥离、精确分片归约、冷却流梯度更新与检查点落盘
- `POST /api/v1/diecast/withdraw`（别名 `/retract`、`/shots/withdraw`、`/shots/retract`）：撤回**已入账**的坏射次；校验射次台账、幂等重试不重复扣减，精确修正热流均值/方差/摘要并按“剔除坏射次的整批反事实重放”更新各冷却回路水阀开度
- `GET /api/v1/diecast/checkpoint`：查询当前规则版次下的最新检查点修订号、型腔热平衡摘要与各冷却回路设定流量
- `GET /api/v1/diecast/audit?limit=30`：查询标定版次列表、批次提交台账、射次撤回收据与审计事件流
- `POST /api/v1/diecast/rollback`：原子回滚激活标定规则版次，作废新版次脏提交并恢复目标版次状态摘要

### 坏射次撤回与发布闸门

撤回不是在旧开度上再追加一次梯度，而是：射次台账（`shot_ledger`）确认“已入账”→ 单事务扣减该射次的 24 位定点贡献并修正批次累加器 → 按提交顺序合并全部批次重建热流矩、逐批复放冷却调度器 → 追加检查点与 `SHOT_WITHDRAWN` 审计。因此撤回后的方差、摘要与水阀开度和“整批从未包含该坏射次”的参考结果严格一致（对拍容差 1e-12，摘要全等）。相同撤回键/同一射次的重试返回原收据，不产生第二次扣减；撤回与版次回滚并发时，过期修订或版次已切换的一方收到 `409`，冲突不破坏活态，迟到的有效采样仍可正常提交。

“核对未完时能否发布、依据什么发布”的运行与发布准则见 [docs/RELEASE_GATE.md](docs/RELEASE_GATE.md)：代码与诊断面可先发布，闭环控水（自动阀控）须以撤回等价对拍、幂等、并发冲突、迟到采样保留与内存/时延基线全绿为放行依据；核对未完成期间采用“保持最近已核对安全开度 + 限速/限幅安全保持 + 人工确认”的降级策略，而不是沿用未核对的旧开度或停发冷却。

详细架构说明与接口契约见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## Phase-2 演进预留挂点

在保持当前 v1 数值与接口契约不变的前提下，设计与规范文档中预留了三类可扩展演进方向：

1. **动态混合微批打包对齐**：支持同一提交窗口内不同模穴数模具的变长微批打包，并在归约前按型腔掩码长度自动对齐。
2. **双版次金丝雀影子回滚隔离**：允许在主规则版次运行的同时挂载只读影子版次并行评估冷隔风险，不污染主检查点序列。
3. **离群分片自适应降权与增量对账快照**：对持续漂移的热电偶分片引入平滑衰减权重，并支持按时间水位导出增量对账快照。

## 可选容器化部署

如需在隔离容器中启动 HTTP 服务（映射宿主机端口 `18456` 至容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18456/healthz
docker compose down
```
