# 配置说明

`common.yaml` 规定五组共享的实验条件，`groups/` 规定各组唯一的 FFN/MoE 差异。`experiment_matrix.csv` 将五组配置与三个种子展开为 15 次预登记运行。

这些 YAML 文件是待实现协议，不是当前可被程序加载的最终配置。后续实现若需要调整字段名，应保持语义和预登记值不变，并在 `docs/decision_log.md` 中记录纯格式性变更。

`selected_learning_rate: null` 是有意保留的待决项。只有 Pilot 完成后才能填入 `3e-4`、`6e-4` 或 `1e-3` 中经过比较的一个值，并让五组共同使用。

