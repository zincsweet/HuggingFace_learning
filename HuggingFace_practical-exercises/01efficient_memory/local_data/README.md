# 用有限显存微调 MacBERT

[分类示例](../claciffication.ipynb)使用 `hfl/chinese-macbert-large` 训练酒店评论分类器。每个设备每批处理 1 条样本，累积 32 步梯度后更新参数，优化器使用 Adafactor。

## 准备数据

将入门篇 `06trainer/local_data` 中的 `ChnSentiCorp_htl_all.csv` 复制到本目录。也可以按[入门篇的数据获取说明](../../../HuggingFace_introduction-basics/04Datasets/local_data/README.md)下载，保存为 `01efficient_memory/local_data/ChnSentiCorp_htl_all.csv`。原始评论可能包含个人信息，请保存在本地。

## 运行顺序

在 `01efficient_memory` 目录打开 Notebook，让 `Path.cwd()` 指向该目录。首次加载模型、分词器及评估指标需要联网。

按第 1 至 9 节依次执行。第 7 节创建 `trainer`，第 8 节训练 1 轮并将检查点写入 `checkpoint/`，第 9 节评估准确率和 F1 并预测示例评论。重启内核后直接运行第 9 节会遇到 `trainer` 未定义的问题，需要先重新创建训练器并训练或载入已经微调的模型。

示例默认启用 `bf16=True`。硬件不支持 BF16 时请改为 `bf16=False`。仅用 CPU 时，还需将末尾 `pipeline` 的 `device=0` 改为 `device=-1`。
