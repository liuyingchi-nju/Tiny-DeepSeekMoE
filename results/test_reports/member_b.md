# 成员 B 运行时测试记录

2026-12-21 在 Windows、Python 3.13.5、PyTorch 2.16.0+cpu、pytest 8.3.4 下执行。分支 `codex/member-b-runtime` 基于 `master` 的 `6c27a6d`。测试使用合成 token，未下载 TinyStories，也未进行 Pilot 选参或正式训练。

| 范围 | 结果 | 说明 |
|---|---|---|
| B 独立测试 | 25 通过 | 22 项运行时测试和 3 个短程联调用例。Dense 与 Full 使用注入的 FFN 测试替身 |
| A 与 B 联合测试 | 44 通过 | 上述 25 项，加上 A 的 12 项核心测试、真实 Dense 和 Full 的 2 项训练恢复测试、五组各 1 项参数量测试 |
| 本分支全仓测试 | 25 通过，27 失败 | 基线中 `tests/core` 12 项、`tests/integration/test_assembly.py` 2 项、`tests/data` 5 项及 `tests/analysis` 8 项均直接抛出 `NotImplementedError` |

三次执行的测试范围有重叠。联合测试使用 `origin/feat/core-moe` 的 `0ccf6da`，未将 A 的改动合入 B。五组参数量测试在 meta 设备上统计唯一参数和每 token 激活的专家参数，短程训练在 CPU 上执行前向、反向、优化、保存及恢复。

## 复跑

从仓库根目录执行，Python 环境需有 torch、numpy、PyYAML 和 pytest。下列命令使用项目的本地虚拟环境。

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
.\.venv\Scripts\python.exe -m pytest -q tests/runtime tests/integration/test_smoke_pipeline.py
.\.venv\Scripts\python.exe -m pytest -q --tb=no
```

若本地已有 A 的提交，可用以下命令在临时目录加载对应版本的 `tinymoe.core`，其余模块仍取自本工作树。

```powershell
git archive --format=zip --output=.venv/core.zip 0ccf6da src/tinymoe/core tests/core
Expand-Archive -LiteralPath .venv/core.zip -DestinationPath .venv/check_a -Force
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -c "import tinymoe,pytest; tinymoe.__path__.insert(0, '.venv/check_a/src/tinymoe'); import tinymoe.core; print(tinymoe.core.__file__); raise SystemExit(pytest.main(['-q','.venv/check_a/tests/core','tests/integration/test_smoke_pipeline.py','tests/runtime']))"
```

## 结论边界

- 训练器在固定小批次上可以过拟合。中断后恢复与连续训练的模型及 AdamW 状态逐项一致。CPU GradScaler 注入无穷梯度后跳过更新，已消费 token 仍被记录。
- 核验测试只在临时目录写入合成运行清单及结果，覆盖预算、种子、配置、检查点与 CSV 的一致性检查。
- CUDA FP16、显存峰值、实际数据吞吐和完整正式流水线仍待验证。当前基线的 `assembly.build_model`、`PackedTokenDataset` 以及最终评测入口待对应成员实现。
