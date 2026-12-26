# Tiny-DeepSeekMoE 实验框架

> 当前状态：`FORMAL_EXPERIMENTS_COMPLETED_DOCS_PENDING`。锁定环境 64 项测试与 CUDA 冒烟通过；五组三颗种子共 15 次正式训练、评测、路由统计和探针均已完成并通过运行核验。最终文档与结果解释待撰写。

本项目用于完成《2026 大模型技术基础》课程大作业中的组件级复现。研究对象是 DeepSeekMoE 的核心计算机制，而不是论文的 2B/16B 规模训练或性能排名。

项目定位为：

**DeepSeekMoE 核心机制的小规模独立实现、消融与路由分析。**

## 已有框架

| 路径 | 用途 |
|---|---|
| `docs/00_scope_and_claims.md` | 确定复现边界、研究问题和允许作出的结论 |
| `docs/01_method_specification.md` | 冻结模型、专家、路由与损失函数的设计规范 |
| `docs/02_data_and_training_protocol.md` | 规定数据、训练预算、调参和检查点协议 |
| `docs/03_evaluation_protocol.md` | 规定指标、统计方法和冗余探针 |
| `docs/实验记录.md` | 正式实验环境、配置、15 次运行任务和交付产物清单，不包含结果分析 |
| `docs/代码分工.md` | 列出三名成员的实现代码和测试代码分工 |
| `docs/decision_log.md` | 记录 Pilot 之后才允许确定的选择 |
| `docs/选题与环境说明.md` | 保留的早期选题、组件与环境提案 |
| `docs/2026大模型技术基础课程大作业.docx` | 课程作业原始要求 |
| `docs/2024.acl-long.70.pdf` | DeepSeekMoE 论文原文 |
| `configs/common.yaml` | 五组共享的骨干、训练预算与评测参数 |
| `configs/groups/*.yaml` | 五组 FFN/MoE 配置 |
| `configs/experiment_matrix.csv` | 预先登记的正式运行矩阵 |
| `templates/` | 运行清单、结果、路由统计和实验日志模板 |
| `src/README.md` | 源码接口骨架、包结构、设计语义与实现边界 |
| `src/tinymoe/` | 已实现核心 MoE、Transformer 运行时、数据、训练、分析、组装和 CLI |
| `tests/`、`tests/README.md` | 核心、运行时、数据、分析与集成测试；锁定环境 64 项全部通过 |
| `requirements.txt` | 模型、数据、配置、报告和测试所需的直接依赖范围 |
| `pyproject.toml` | 包发现、依赖、开发工具、测试路径及未来 `tinymoe` 命令入口；与 requirements 保持一致 |
| `results/README.md` | 记录 Pilot 学习率选择摘要；正式结果尚未产生 |

## 明确不包含的内容

- 当前默认 Python 环境不满足 `requirements.txt`，正式实验前需在独立环境重跑并锁定版本。
- 当前没有下载 TinyStories、运行 Pilot、训练模型或生成正式指标。
- 当前已初始化本地 Git 仓库，但尚未配置公开远端，也没有最终 README 实验结果。
- 当前配置是待实现的协议，不是可以直接交给框架运行的代码配置。

## 下一步的顺序

1. 在 D 盘建立 Python 3.11 环境并安装 `requirements.txt`。
2. 生成并校验 TinyStories token 流，保存环境快照与版本哈希。
3. 运行 `tinymoe smoke-test` 和全量 pytest。
4. 选择学习率，将 Pilot 结果写入 `docs/decision_log.md` 并更新 `configs/common.yaml`。
5. 计算资源允许时按 `configs/experiment_matrix.csv` 补齐正式运行、评测与探针。
6. 根据真实结果更新 README；不得把未运行配置写成实验结果。

## 文档层级

- 本 README 和设计文档是当前事实来源。
- `docs/选题与环境说明.md` 是保留的早期提案，其中“15M–30M 级模型”、论文冗余分析的章节号以及直接依赖免费 T4 的表述不再作为执行依据。
- 论文原文用于核对机制；本项目是否忠实实现，以 `docs/01_method_specification.md` 中列出的范围为准。
