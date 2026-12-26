# Tiny-DeepSeekMoE：细粒度专家与共享专家的消融实验

## 小组成员与分工

| 成员 | 姓名 | 学号 | 负责模块 |
| --- | --- | --- | --- |
| A | 陈陆源 | 241250070 | `src/tinymoe/core/`：SwiGLU 专家、Top-K 路由、均衡损失、Dense/MoE 层、工厂；`src/tinymoe/assembly.py`：模型组装 |
| B | 洪昕成 | 231250121 | `src/tinymoe/runtime/`：配置加载、Transformer 骨干、训练器、检查点、环境、种子、运行清单、Pilot 基准；训练和核验入口 `cli/train.py`、`cli/benchmark.py`、`cli/main.py`、`cli/verify_run.py` |
| C | 刘映池 | 241250063 | `src/tinymoe/data/`：Tokenizer、数据准备、窗口 Dataset；`src/tinymoe/analysis/`：NLL/PPL、路由统计、屏蔽探针、汇总绘图；数据、评测和报告入口 `cli/prepare_data.py`、`cli/smoke_test.py`、`cli/evaluate.py`、`cli/probe.py`、`cli/report.py` |

本项目由三位成员共同完成，是《2026 大模型技术基础》课程大作业。模块与测试的分工见[代码分工](docs/代码分工.md)，个人贡献可结合各自账号的 Git 提交记录查看。

## 选题背景

混合专家模型（MoE）为每个 token 选择少数专家参与计算。一个自然的问题是，在每个 token 使用相同前馈网络宽度的条件下，把专家切得更细、让一部分专家始终参与计算，能否改善下一词元预测？如果去掉负载均衡损失，路由器又会把多少计算集中到少数专家上？

我们依据 [DeepSeekMoE 论文](https://aclanthology.org/2024.acl-long.70/)，用 PyTorch 独立实现核心组件，在 TinyStories 上从随机初始化开始训练。五组配置各运行三个随机种子，共 **15 次正式实验**。本项目研究单卡、小模型和短训练预算下的行为，结论限于这一实验条件。

**Full 组的平均测试负对数似然（NLL）最低，为 1.9347。**单独细分专家时，平均测试 NLL 从 Standard MoE 的 1.9405 升至 1.9481。关闭负载均衡后，最繁忙专家相对平均负载的倍数从 1.25 升至 2.49。

[实验结果](#实验结果) · [运行方法](#运行方法) · [正式实验记录](docs/实验记录.md) · [参考资料与许可证](#参考资料与许可证)

## 方法与实验设计

五组共用 6 层 Decoder-only Transformer，隐藏维度 384，6 个注意力头，每头 64 维，上下文长度 256。骨干采用因果自注意力、RoPE 和 Pre-RMSNorm，前馈层使用无偏置 SwiGLU，输入词嵌入与输出头共享权重，dropout 为 0。

| 实验组 | 共享专家 | 路由专家 | 单个 FFN 宽度 | 每个 token 激活 | 均衡系数 α | 总参数量 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Dense | 0 | 0 | 1024 | 1 个稠密 FFN | 0 | 29.92 M |
| Standard MoE | 0 | 8 | 512 | Top-2 | 0.01 | 51.17 M |
| Fine-grained Only | 0 | 16 | 256 | Top-4 | 0.01 | 51.19 M |
| DeepSeekMoE Full | 1 | 15 | 256 | 1 共享 + Top-3 | 0.01 | 51.19 M |
| Full without Balance | 1 | 15 | 256 | 1 共享 + Top-3 | 0 | 51.19 M |

五组每个 token 的激活 FFN 宽度均为 1024。四个 MoE 组的总 FFN 宽度均为 4096，Dense 的总宽度为 1024。比较 Dense 和 MoE 时需要同时考虑总参数量的差异。

- **路由器**只对路由专家做 softmax，选出概率最高的 K 个，沿用原概率加权求和。共享专家处理所有 token，输出直接相加。Transformer 块统一添加外层残差。
- **训练目标**为下一 token 交叉熵加上各 MoE 层均衡损失的算术平均。关闭均衡损失时仍记录路由分配。验证和测试的 NLL 均不含辅助损失。
- **屏蔽探针**先冻结 Standard 和 Full 的参数，对每个 token 屏蔽概率最高的 r 个路由专家，从剩余候选中补足原有的 K 个。保留原门控概率，共享专家照常运行，测量相对未屏蔽时的 NLL 增量。

实现见 [MoE 组件](src/tinymoe/core/)、[Transformer 与训练器](src/tinymoe/runtime/)、[数据管线](src/tinymoe/data/)和[评测分析](src/tinymoe/analysis/)。公式与对照条件见[方法规范](docs/01_method_specification.md)。

### 数据与训练预算

使用 TinyStories 官方训练集的前 4,000 万个 token。官方验证集依次取两个互不重叠的 100 万 token 片段，分别作为开发集和最终测试集。使用 GPT-2 BPE 分词，词表大小为 50,257，故事间插入 EOS（50256），按 `uint16` 连续存储。输入与预测目标错开一个 token。

| 项目 | 正式设置 |
| --- | --- |
| 随机种子 | 1337、2025、2026，各组使用相同的数据顺序 |
| 训练预算 | 每步 8 个窗口 × 256 tokens × 4 次梯度累积 = 8,192 tokens，共 4,882 步，每次运行消费 39,993,344 tokens |
| 优化器 | AdamW，β₁ = 0.9，β₂ = 0.95，权重衰减 0.1，梯度裁剪阈值 1.0 |
| 学习率 | 预热 100 步至 0.001，随后余弦衰减至 0.0001 |
| 精度 | FP16 AMP + GradScaler，路由概率和辅助损失使用 FP32 |
| 监控与评测 | 每 500 步在开发集前 262,144 个 token 上监控并保存最新状态。主结果统一使用预算末尾的 `final.pt` |

详见[公共配置](configs/common.yaml)、[五组配置](configs/groups/)、[运行矩阵](configs/experiment_matrix.csv)和[学习率选择记录](docs/decision_log.md)。

## 实验结果

15 次运行均已完成训练、评测和核验，记录的溢出跳步数均为 0。开发集和测试集分别按完整的 256-token 窗口评测 **999,936 个目标 token**。下表的负对数似然（NLL）和困惑度（PPL）均为三个种子的**均值 ± 样本标准差**，越低越好。吞吐量为三次正式运行的平均值。

| 实验组 | 开发集 NLL ↓ | 测试集 NLL ↓ | 测试集 PPL ↓ | 吞吐量（tokens/s）↑ |
| --- | ---: | ---: | ---: | ---: |
| Dense | 1.9882 ± 0.0093 | 1.9904 ± 0.0089 | 7.3189 ± 0.0650 | **34,372** |
| Standard MoE | 1.9379 ± 0.0029 | 1.9405 ± 0.0022 | 6.9625 ± 0.0156 | 19,824 |
| Fine-grained Only | 1.9455 ± 0.0035 | 1.9481 ± 0.0033 | 7.0155 ± 0.0231 | 13,473 |
| DeepSeekMoE Full | **1.9321 ± 0.0041** | **1.9347 ± 0.0038** | **6.9218 ± 0.0266** | 13,740 |
| Full without Balance | 1.9477 ± 0.0105 | 1.9498 ± 0.0111 | 7.0273 ± 0.0779 | 14,051 |

数据来源为[逐次运行指标](results/final/main_results.csv)和[跨种子汇总](results/final/seed_summary.csv)。每个种子先由自身的 NLL 计算 PPL，再对三个 PPL 汇总。

![五组模型在 TinyStories 开发集上的语言模型损失随已训练 token 数变化](results/final/validation_curves.png)

### 从消融实验看各组件的影响

- 在 Fine-grained Only 的 16 个专家中**固定 1 个为共享专家**，并把路由选择从 Top-4 改为 Top-3 后，平均测试 NLL 降低约 0.0134。Full 的平均吞吐量约为 Dense 的 40%，相同激活宽度下仍有明显的运行成本差异。
- 为比较**负载均衡**效果，我们在测试集上对每层计算最繁忙路由专家接收的 token 数与该层路由专家平均值之比，再对 6 层、3 个种子取平均。Full 为 **1.25**，关闭均衡后为 **2.49**。两组都没有零负载的路由专家。见[路由明细](results/final/routing_metrics.csv)和[负载分布图](results/final/routing_health.png)。
- **屏蔽每个 token 概率最高的 1 个路由专家**后，Standard 的测试 NLL 平均增加 **1.784**，Full 增加 **1.190**。两组分别屏蔽了 1/8 和 1/15 的候选专家，扰动比例不同。该实验只能说明对屏蔽的敏感程度，无法直接推断专家的语义重叠。见[逐次探针结果](results/final/redundancy_probe.csv)。

![冻结模型后，屏蔽不同比例的路由专家引起的测试 NLL 增量](results/final/masking_probe.png)

以上比较基于三个种子，属于小规模描述性观察。评测规则及结论边界见[评测协议](docs/03_evaluation_protocol.md)和[研究范围](docs/00_scope_and_claims.md)。

## 运行方法

正式实验使用 Windows 10、Python 3.11.1、PyTorch 2.5.1+cu121、CUDA Runtime 12.1、NVIDIA 驱动 560.94 和 RTX 4060 Laptop GPU（8,187 MiB）。完整依赖见 [requirements.lock.txt](requirements.lock.txt)。以下命令在仓库根目录的 PowerShell 中依次执行。

### 1. 安装依赖并自检

```powershell
py -3.11 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONPATH = (Resolve-Path .\src).Path
$artifacts = Join-Path (Split-Path $PWD.Path -Parent) "Tiny-DeepSeekMoE-artifacts"
& $python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
& $python -m pip install -r requirements.lock.txt
& $python -m pytest -q
& $python -m tinymoe smoke-test --device cpu --seed 1337
```

项目包含 64 项测试。首次运行分词测试时，`tiktoken` 需要联网下载 GPT-2 词表。仅做 CPU 自检和结果汇总时，可将两条安装命令换成 `& $python -m pip install -r requirements.txt`。其他 PyTorch 构建见[官方安装说明](https://pytorch.org/get-started/previous-versions/)。

### 2. 用已提交的 CSV 重新生成报告

无需下载数据集或训练模型。以下命令将汇总表、负载分布图和屏蔽探针图写到独立目录，保留仓库中的原始结果。

```powershell
& $python -m tinymoe report `
    --per-seed results/final/main_results.csv `
    --routing results/final/routing_metrics.csv `
    --probe results/final/redundancy_probe.csv `
    --output-dir "$artifacts\report"
```

重绘开发集曲线还需用 `--training-metrics` 传入合并的逐步训练日志。仓库保留了[曲线图](results/final/validation_curves.png)，完整训练日志、二进制数据和检查点未提交。

### 3. 从头复跑 15 次正式实验

此步骤需要 CUDA GPU、可用的 `nvidia-smi` 和网络连接。先生成数据并记录本机环境，再将三个文件的 SHA-256 与[实验记录](docs/实验记录.md)第 3 节核对。

```powershell
& $python -m tinymoe smoke-test --device cuda --seed 1337
& $python -m tinymoe prepare-data --output-dir "$artifacts\data"
& $python -c "import sys; from pathlib import Path; from tinymoe.runtime.environment import capture_environment, write_environment_snapshot; write_environment_snapshot(capture_environment(), Path(sys.argv[1]))" "$artifacts\environment.frozen.json"

$queue = @{ Project = $PWD.Path; Python = $python; Artifacts = $artifacts }
.\scripts\run_remaining_experiments.ps1 @queue -DryRun
```

检查预演输出后执行下列命令。[实验脚本](scripts/run_remaining_experiments.ps1)会依次训练、评测、运行适用的屏蔽探针、核验清单，并**更新仓库的 `results/final/`**。脚本内的分词器版本、数据准备日期和缓存路径沿用原实验设置，换环境重跑前请按实际情况核对，尤其是脚本中固定的 `D:\hf-cache\tiny-deepseekmoe`。

```powershell
.\scripts\run_remaining_experiments.ps1 @queue
& $python -m tinymoe verify-run "$artifacts\runs\full_s1337\run_manifest.json"
```

运行目录位于 `$artifacts\runs\<run_id>\`。重新执行脚本时会跳过已完成的训练，并尝试从中断运行的 `latest.pt` 恢复。单项命令的参数可用 `& $python -m tinymoe train --help` 查看。

## 参考资料与许可证

- Damai Dai 等，[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://aclanthology.org/2024.acl-long.70/)，ACL 2024。[论文 PDF](docs/2024.acl-long.70.pdf)
- [DeepSeek 官方仓库](https://github.com/deepseek-ai/DeepSeek-MoE)的代码采用 [MIT 许可证](https://github.com/deepseek-ai/DeepSeek-MoE/blob/main/LICENSE-CODE)。本组仅参考其公式和实现细节，独立编写核心组件。所有模型从头训练，未使用 DeepSeek 或 GPT-2 的预训练模型权重。
- [Ronen Eldan 与 Yuanzhi Li 的 TinyStories 数据集](https://huggingface.co/datasets/roneneldan/TinyStories)采用 CDLA-Sharing-1.0。GPT-2 BPE 由 `tiktoken` 提供。

| 直接依赖与来源 | 用途 | 许可证 |
| --- | --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch) | 模型、自动求导与混合精度训练 | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/v2.5.1/LICENSE) |
| [Hugging Face Datasets](https://github.com/huggingface/datasets) | 流式读取 TinyStories | [Apache-2.0](https://github.com/huggingface/datasets/blob/main/LICENSE) |
| [tiktoken](https://github.com/openai/tiktoken) | GPT-2 BPE 编解码 | [MIT](https://github.com/openai/tiktoken/blob/main/LICENSE) |
| [NumPy](https://github.com/numpy/numpy) | 数组与二进制数据流 | [BSD-3-Clause](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| [PyYAML](https://github.com/yaml/pyyaml) | 配置加载 | [MIT](https://github.com/yaml/pyyaml/blob/main/LICENSE) |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | 结果绘图 | [Matplotlib License](https://github.com/matplotlib/matplotlib/blob/main/LICENSE/LICENSE) |
| [tqdm](https://github.com/tqdm/tqdm) | 进度显示 | [MIT 与 MPL-2.0，依贡献而定](https://github.com/tqdm/tqdm/blob/master/LICENCE) |
| [pytest](https://github.com/pytest-dev/pytest) | 单元测试与集成测试 | [MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
