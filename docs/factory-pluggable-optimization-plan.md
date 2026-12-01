# Factory 与 Pluggable 架构优化方案

> 实施状态（2026-08-10）：Phase 0–4 的工厂、插件、运行时与可靠性主线已落地。
> 当前基线为 202 passed、0 skipped；内建算法的全量 typed-config 迁移，以及
> SAC done mask、TD3 命名/公式一致性验证，保留为独立算法专项任务。

## 1. 审查结论

当前项目具备三元算法抽象（Net / Agent / Calculate）和惰性注册表，但仍是“全局函数 + 硬编码分支”的简单工厂，不是真正的可插拔架构。算法、运行模式、Redis、序列化和 checkpoint 均由 entrypoint 或 worker 直接构造，外部扩展必须修改 `rl_server` 核心代码。

建议采用两层设计：**Factory 负责按稳定契约创建实例，Plugin Manager 负责发现并注册实现**。先修复训练链路和数据契约，再迁移工厂；否则插件化会固化现有错误。

审查基线（2026-08-10）：`pytest tests/ -q` 为 **152 passed、22 skipped、4 warnings**。警告表明当前环境没有启用 `pytest-timeout`，30 秒限制实际未生效。

## 2. 关键问题与优先级

| 优先级 | 模块 | 代码事实 | 风险 / 优化方向 |
|---|---|---|---|
| P0 | DQN 数据契约 | agent 产生 `[state, action, reward, done, version]`，calculator 使用 `samples[i][4]` 作为 done | 版本号被当作终止标志；改用具名 `Transition` / `SampleBatch`，增加 producer-consumer contract test |
| P0 | 分布式运行 | `sample.py` 只 `push_exps()`，`grads.py` 只 `pop_grads()`；没有远程 trainer 消费 `pop_exps()` 并 `push_grads()` | Compose 链路不闭环；新增 trainer entrypoint/service 和真实端到端测试 |
| P0 | 分布式评估 | Compose 的 checker 执行 `check.py`，但该入口不读取 Redis 中持续发布的模型 | checker 评估的是新建/指定 checkpoint 模型；新增模型订阅式 evaluator 或明确拆分 offline/online check |
| P0 | EntryPoint | `sample.py`、`grads.py`、`check.py` 默认配置路径使用 `../..`，与实际包结构不符 | 默认命令找不到配置；统一 `importlib.resources` 或单一 `default_config_path()` |
| P0 | 设备选择 | `set_device()` 写模块变量 `MODEL_CONFIG_DEVICE`，但 PPO/SAC/TD3/MicroRTS 读取 `MODEL_CONFIG['DEVICE']` | CLI device 对多数算法无效；将 device 注入 `AlgorithmContext`，禁止修改模块全局变量 |
| P0 | 优化器状态 | 多数 `update_state()` 每次重新创建 Adam | 动量状态永久丢失；优化器应由 learner/algorithm instance 持有并进入 checkpoint |
| P1 | 算法注册 | `_lazy_load()` 是七路 `if/elif`；`register()` 无重复、类型、签名校验，测试直接修改 `_REGISTRY` | 引入实例化 Registry、不可变 `AlgorithmSpec`、明确冲突策略和隔离测试 fixture |
| P1 | 算法配置 | `current_env_name`、`TRAIN_CONFIG`、`MODEL_CONFIG` 是模块全局量，YAML 超参没有注入算法 | 同进程不能安全运行不同环境；改为显式、不可变、分层配置对象 |
| P1 | Worker 生命周期 | blocking `Queue.get/put` 无 timeout，`queue.Full/Empty` 分支部分不可达；停止直接 `terminate()`；异常循环持续重试 | 定义 `WorkerRunner` 生命周期、有限等待、退避、先 cooperative shutdown 后强制终止 |
| P1 | 梯度聚合 | `grads_version` / `sample_version` 被读取但不校验；`zip` 会静默截断梯度 | 增加 stale policy、shape/count 校验、聚合指标及拒绝原因 |
| P1 | Redis 安全 | 聚合器启动时对两个 DB 执行 `FLUSHALL`；键无 namespace/run id；反序列化使用 pickle | 可能删除同实例其他数据；改为带运行 ID 的 key prefix 和定向删除，并为 payload 加 schema/version |
| P1 | 配置 | `validate_config()` 未接入；各 entrypoint 重复把 YAML 字段转换成 Redis 旧格式；多个配置键未被消费 | 在 composition root 完成解析、类型校验和转换；未知/无效字段 fail fast |
| P2 | 抽象契约 | base class 只抛 `NotImplementedError`，缺少 ABC、泛型、能力描述及 close | 使用 `Protocol`/ABC，明确 sample、gradient、metrics、resource lifecycle 类型 |
| P2 | 测试 | 22 项依赖性 skip；大量测试直接导入具体算法和全局量；缺少 entrypoint、插件冲突、卸载、兼容性测试 | 建立 contract test suite，所有内建及第三方插件复用同一套测试 |

算法专项还应验证：Gymnasium 的 `terminated or truncated` 语义；SAC target 是否按 done mask；TD3 实现与命名契约是否一致；checkpoint 是否保存 optimizer、配置指纹和插件版本。这些应作为独立正确性任务，不与架构重构混在同一提交。

### 2.1 逐模块处置建议

| 目录 | 保留 | 重构重点 |
|---|---|---|
| `core/` | 网络、buffer、action selector 的算法无关定位 | base 改为可验证协议；消息改为具名类型；buffer 增加输入/容量检查 |
| `algorithms/` | Net / Agent / Calculate 三组件边界 | 移除模块全局环境/设备/超参；spec 自注册；合并 PPO/SAC/TD3 重复 rollout/GAE 工具 |
| `config/` | YAML merge 与环境变量插值 | 引入 typed config 和 mode-aware validation；插件拥有自己的配置 schema |
| `transport/` | Redis 重试、压缩梯度思路 | 按 queue/store 协议拆分；统一异常语义；namespace 替代全库清理；限制不可信 pickle |
| `workers/` | sampler/trainer/checker/aggregator 职责 | 构造器注入 factory 与 ports；统一 lifecycle/backoff/heartbeat；拒绝过期梯度 |
| `entrypoints/` | 独立 CLI 场景 | 只解析参数并调用 application service；统一配置路径；补 trainer 与在线 evaluator |
| `utils/` | checkpoint 原子临时文件、旋转日志、seed/signal | checkpoint 纳入 optimizer/plugin metadata；日志配置由 YAML 注入；shutdown 状态按 run 隔离 |
| `tests/` | unit/smoke/integration 分层 | 增加通用插件 contract suite、两种 transport 参数化测试及真实 CLI/Compose 闭环 |

## 3. 目标架构

```text
CLI / Application
       |
       v
CompositionRoot(config, PluginManager)
       |
       +--> AlgorithmFactory --> AlgorithmSpec --> Net / Agent / Learner
       +--> TransportFactory --> QueueTransport / ModelStore / ControlStore
       +--> RuntimeFactory   --> local / distributed runners
       +--> SerializerFactory / CheckpointStore / MetricSink
```

核心层只能依赖契约；Redis、Gymnasium、TensorBoard 和具体算法属于适配器或插件。Factory 不做发现，Plugin Manager 不创建业务对象，两者职责分开。

建议核心类型：

```python
@dataclass(frozen=True)
class AlgorithmContext:
    algorithm: Mapping[str, Any]
    environment: Mapping[str, Any]
    device: torch.device
    seed: int

@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    api_version: str
    create_net: Callable[[AlgorithmContext], AlgoBaseNet]
    create_agent: Callable[[AlgorithmContext, AlgoBaseNet, bool], AlgoBaseAgent]
    create_learner: Callable[[AlgorithmContext, AlgoBaseNet], AlgoBaseCalculate]
    capabilities: frozenset[str]
```

`AlgorithmRegistry.resolve(name)` 返回 spec，`AlgorithmFactory.create_bundle(name, context)` 统一创建并检查类型、设备和 capability。保留现有 `create_net/create_agent/create_calculate` 作为一轮发布周期的兼容 facade，但内部委托给默认 factory，并发出 deprecation warning。

## 4. 插件发现模型

项目目前缺少 `pyproject.toml`，无法提供标准 Python entry point。建议新增包元数据并定义插件组：

```toml
[project.entry-points."rl_server.algorithms"]
dqn_classic = "rl_server.algorithms.dqn.plugin:plugin"

[project.entry-points."rl_server.transports"]
redis = "rl_server.transport.redis_plugin:plugin"
```

发现顺序固定为：内建插件 → Python entry points → 配置中的开发模块。默认拒绝重名；只有显式 `plugins.allow_override: true` 才允许覆盖，并记录来源、包版本和 API 版本。生产环境可禁用开发模块导入。

插件对象至少实现 `register(registries)`，不得在 import 阶段连接 Redis、创建 Gym 环境或分配 GPU。`PluginManager.load()` 应支持 allowlist、单插件失败隔离、API major version 校验和 `list-plugins` 诊断命令。

## 5. Transport 与 Runtime 插件化边界

不要直接把 `RedisCache` 注册为一个大接口。先拆成小契约：

- `ExperienceQueue.put/get`
- `GradientQueue.put/get`
- `ModelStore.publish/load/version`
- `ControlStore.requested_shutdown`
- `CheckpointStore.save/load`

本地 multiprocessing 和 Redis 分别实现这些协议，worker 只接收接口实例。`RuntimeFactory` 根据 `runtime.mode: local|distributed` 组装 runner，而不是让每个 entrypoint 重复拼装依赖。Serializer 作为 transport 配置项注入，payload 使用带 `schema_version`、`run_id`、`algorithm` 和模型版本的 envelope。

## 6. 分阶段实施

### Phase 0：冻结行为并修正 P0（2–4 天）

1. 引入具名消息类型并修复 DQN done/version、truncated、device 和 optimizer 状态。
2. 修复默认配置定位，接入 schema 校验。
3. 补齐 distributed trainer；Compose 加 trainer service。
4. 安装/校验测试插件，新增 CLI 默认启动、数据契约和分布式闭环测试。

**退出标准：** 无 pytest warning；本地与 fakeredis/真实 Redis 最小闭环通过；P0 都有回归测试。

### Phase 1：实例化 Factory（2–3 天）

1. 新建 `rl_server/factories/` 与 `rl_server/contracts/`。
2. 实现 `AlgorithmSpec`、`AlgorithmRegistry`、`AlgorithmFactory`、`AlgorithmContext`。
3. 将七个内建算法改为显式 spec；去除 `_lazy_load()` 分支和模块全局设备修改。
4. facade 保持旧 API，worker 改为构造器注入 factory。

**退出标准：** 注册表无进程全局测试污染；重复注册、未知插件、签名错误和并行多环境均有测试。

### Phase 2：标准插件发现（2–3 天）

1. 增加 `pyproject.toml` 与 `importlib.metadata.entry_points()` loader。
2. 支持外部算法包和开发模块，加入 API/version/capability 校验。
3. 增加 `python -m rl_server.entrypoints.plugins list|validate`。
4. 建立最小示例插件，CI 以独立 wheel 安装验证，不允许修改核心 registry。

**退出标准：** 外部 wheel 安装后可被发现、训练、评估和卸载；冲突行为确定且可诊断。

### Phase 3：Transport / Runtime 可插拔（3–5 天）

1. 拆分 RedisCache 接口，完成 multiprocessing 与 Redis adapters。
2. 建立 composition root 与 `RuntimeFactory`，合并重复 entrypoint 装配代码。
3. 引入 run namespace，移除 `FLUSHALL`；加入消息版本和 stale-gradient policy。
4. MetricSink、Serializer、CheckpointStore 逐步抽离，避免一次性大改。

**退出标准：** worker contract tests 可对 local/Redis 两套实现参数化运行；切换 transport 无需改 worker。

### Phase 4：可靠性与发布（持续）

增加优雅退出、队列背压、重试预算、可观测指标、checkpoint 恢复兼容矩阵和插件安全文档。插件 API 使用语义化版本；breaking change 先提供 adapter 与弃用周期。

## 7. 推荐提交顺序

每项独立提交并保持可回滚：`fix: align sample contract` → `fix: complete distributed trainer flow` → `refactor: introduce algorithm factory` → `feat: discover algorithm plugins` → `refactor: inject transport contracts`。不要在同一提交中同时修改算法公式和插件框架。
