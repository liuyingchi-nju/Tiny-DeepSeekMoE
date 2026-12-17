# Tiny-DeepSeekMoE 实验框架

> 当前状态：`FULL_CODE_SCAFFOLD_ONLY`。已建立实验设计、记录框架、完整代码地图、命令入口和对应测试声明；所有计算主体仍是 `TODO`／`NotImplementedError`，没有模型、路由、数据、训练或评测的具体实现，也没有产生实验结果。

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
| `src/tinymoe/` | 含核心、运行时、数据、分析、组装和 CLI 的完整文件地图；尚无计算实现 |
| `tests/`、`tests/README.md` | 按模块和集成层建立的测试声明；测试体均为 TODO，尚不可当作已通过的测试 |
| `requirements.txt` | 模型、数据、配置、报告和测试所需的直接依赖范围 |
| `pyproject.toml` | 包发现、依赖、开发工具、测试路径及未来 `tinymoe` 命令入口；与 requirements 保持一致 |
| `results/README.md` | 记录当前尚无实验结果 |

## 明确不包含的内容

- 当前已有生产与测试的 `.py` 声明文件，但所有函数体均未实现，没有可执行训练或评测程序。
- 当前没有下载数据、训练模型或生成指标。
- 当前已初始化本地 Git 仓库，但尚未配置公开远端，也没有最终 README 实验结果。
- 当前配置是待实现的协议，不是可以直接交给框架运行的代码配置。

## 下一步的顺序

1. 小组确认研究范围、五组配置和评测协议。
2. 按 `docs/代码分工.md` 确认三名成员的实现代码和测试代码责任。
3. 按各自分工启动独立实现与单元测试。
4. 通过单层正确性检查与小批过拟合后，才运行 Pilot。
5. Pilot 结果写入 `docs/decision_log.md`，冻结学习率等待定参数。
6. 按 `configs/experiment_matrix.csv` 执行正式运行，并用 `templates/` 记录结果。

## 文档层级

- 本 README 和设计文档是当前事实来源。
- `docs/选题与环境说明.md` 是保留的早期提案，其中“15M–30M 级模型”、论文冗余分析的章节号以及直接依赖免费 T4 的表述不再作为执行依据。
- 论文原文用于核对机制；本项目是否忠实实现，以 `docs/01_method_specification.md` 中列出的范围为准。
