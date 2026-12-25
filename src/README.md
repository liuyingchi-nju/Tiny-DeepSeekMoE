# 源码接口骨架

此目录提供完整复现代码地图。C 负责的数据流、Tokenizer、语言模型指标、路由统计、屏蔽探针、结果汇总绘图以及 `prepare_data`、`report` 入口已实现；A、B 的模型与训练核心、组装和依赖模型的命令仍为 `NotImplementedError` 和 `TODO`。

## 包结构

```text
src/tinymoe/
  contracts.py             三组共享的数据契约与 Protocol，不归任何单人独占修改
  assembly.py              将 core 工厂注入 runtime 骨干的集成边界
  __main__.py              `python -m tinymoe` 的占位入口
  core/                    A：独立 MoE 数学组件
    expert.py              SwiGLU 专家定义
    router.py              Top-K 路由与可选推理屏蔽
    balance.py             专家级均衡损失
    moe_layer.py           Dense 对照与 DeepSeekMoE 统一外接口
    factory.py             根据配置构造具体 FFN 的边界
  runtime/                 B：骨干与训练系统
    config.py              YAML 到强类型训练配置
    backbone.py            Transformer block/backbone，注入 FFN 工厂
    checkpoint.py          检查点保存与恢复
    trainer.py             优化器、AMP、累积、日志和训练状态
    environment.py         软件硬件环境快照与冻结检查
    seeding.py             随机种子与 worker 种子
    manifest.py            15 次运行的登记、运行清单和核验
    benchmark.py           Pilot 吞吐、显存和溢出统计
  data/                    C：数据管线
    streams.py             uint16 数据准备与窗口 Dataset
    tokenizer.py           GPT-2 BPE 与 EOS 文档编码边界
  analysis/                C：评测、统计和探针
    lm_metrics.py          验证 NLL/PPL
    routing_metrics.py     专家负载与健康统计
    redundancy_probe.py    屏蔽高概率路由专家后的 NLL 探针
    postprocess.py         种子汇总、表和图
  cli/                     全生命周期命令声明
    main.py                总入口与子命令分发
    prepare_data.py        数据准备
    smoke_test.py          Dense/Full 集成冒烟测试
    benchmark.py           Pilot 计时
    train.py               正式或恢复训练
    evaluate.py            检查点评测
    probe.py               冗余探针
    report.py              表格与图
    verify_run.py          运行清单与交付核验
```

三人的实现代码和测试代码分工见 `docs/代码分工.md`。

## 已冻结的设计语义

- FFN 返回的是**不带外层残差的增量**；残差由 `TransformerBlock` 统一添加，Dense 与 MoE 走同一个块接口。
- 路由器的 `probabilities`、`selected_indices` 和 `selected_weights` 用于训练；对外输出的 `RoutingTrace` 必须 detached。
- Dense 的 `auxiliary_loss` 与 `routing` 都为 `None`；MoE 始终返回路由轨迹，只有启用了均衡损失的组返回标量 `auxiliary_loss`。
- 冗余探针只能通过 `RoutingIntervention` 调用普通模型前向，不直接读取或修改私有路由器属性。
- `contracts.py` 是三方唯一共享的 Python 接口。并行阶段不得擅自改变字段含义、形状或默认值。
- 角色 B 只负责模型运行时，不处理原始语料；角色 C 从数据流到最终图表拥有完整的评测输入链路。
- `assembly.py`、`cli/main.py`、`cli/smoke_test.py` 和 `cli/verify_run.py` 是集成文件，三方独立开发通过后才进入实现。
- `tests/data/` 与 `tests/analysis/` 的 13 条测试已全部通过；其余测试仍为声明。

## 当前边界

剩余 `TODO(A-...)`、`TODO(B-...)`、`TODO(INT-...)` 和依赖它们的命令仍是未来实现任务。`requirements.txt` 与 `pyproject.toml` 已声明直接依赖范围，但精确版本和匹配的 PyTorch/CUDA 轮子仍须在正式环境验证后锁定。当前没有可训练命令，也没有可以填入结果目录的正式指标。实现须继续服从 `docs/` 中的方法、数据、评测和结论边界。
