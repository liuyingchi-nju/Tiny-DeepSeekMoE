# 成员 B 运行时

从仓库根目录使用 `python -m tinymoe`。未安装项目包时，PowerShell 可设置 `$env:PYTHONPATH = "src"`。运行时测试和联调命令见[测试记录](../../../results/test_reports/member_b.md)。

## 接口与数据

- `load_experiment_specs(common_path, group_path)` 读取正式配置。预登记文件仍保留 `selected_learning_rate: null`，Pilot 通过 `pilot_learning_rate` 单独传入候选值。
- `TransformerBackbone(spec, build_feed_forward)` 每层独立调用一次工厂。FFN 返回增量，块负责残差，训练器计算各层辅助损失的均值。
- 调用者须在构造模型前调用 `set_global_seeds(seed)`。模型所在设备决定训练设备。CPU 短程测试使用 FP32，正式入口使用 CUDA AMP。
- `Trainer.train_step((x, y))` 接收完整有效批次，形状为 `[微批大小 × 累积次数, 上下文长度]`。数据集按顺序给出已经错开一个 token 的输入与目标，训练器不再平移。每个微批单独前向、反向，之后统一裁剪和更新。
- `step` 为消费批次的次数，`completed_steps` 仅统计成功更新。当前保守规则是出现跳步就记录失败，保留原预算和日志，不补吃额外 token。日志除模板字段外还包含 `routed_counts_by_layer_json`，关闭均衡损失时仍记录路由计数。

## 命令与交接

`benchmark` 和 `train` 依赖 A 的 `assembly.build_model` 与 C 的 `PackedTokenDataset`。可先用各命令的 `--help` 检查参数。

```powershell
python -m tinymoe benchmark --group configs/groups/dense.yaml --train-bin data/train.bin --dev-bin data/validation_dev.bin --learning-rate 0.0003 --warmup-steps 10 --steps 100 --device cuda
python -m tinymoe train --help
python -m tinymoe verify-run results/runs/dense_s1337/run_manifest.json
```

Pilot 只输出 JSON，计时不含预热与开发集验证。示例学习率仅为候选值。正式训练前须根据 Pilot 决策填写公共学习率并冻结环境。用 `write_environment_snapshot(capture_environment(), path)` 保存环境 JSON，正式命令的 `--environment` 读取该文件。依赖哈希基于按名称及版本排序的已安装包清单。

正式命令按 `--run-id` 查找预登记配置与种子。用 `--decision` 记录决策条目，`--monitor-start` 表示开发集的起始窗口编号，从 0 开始。最终测试集只核对文件长度和哈希。相同命令追加 `--resume` 从运行目录内的 `latest.pt` 恢复。正式目录另保留 `best_dev.pt`、`final.pt`、环境快照、训练日志与运行清单。

成功训练后的清单状态为 `trained`。最终评测阶段需补齐 `artifacts.main_result_row` 指向的 CSV 和 MoE 的 `artifacts.routing_metrics_csv`，路径相对清单目录。路由表使用 `checkpoint_kind=final`，层号和专家编号从 0 开始。评测完成后将 `run.status` 设为 `completed`，`outcome.completed_as_planned` 设为真，再执行只读核验。核验使用对应版本的配置和运行矩阵，可用 `--matrix` 指定其位置。
