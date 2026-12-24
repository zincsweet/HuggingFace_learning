# 句子相似度训练数据

[交叉编码器](../cross_model.ipynb)和[双编码器](../dual_model.ipynb)读取同一份句对数据。请在 `05sentence_similarity` 目录打开 Notebook，确保当前工作目录下有 `data/train_pair_1w.json`。

1. 在 [zyds/transformers-code 的句子相似度示例](https://github.com/zyds/transformers-code/blob/master/02-NLP%20Tasks/12-sentence_similarity/train_pair_1w.json)中选择 **Download raw file**，将文件保存在本目录，保留原文件名。使用前请核对上游数据说明。
2. 按顺序运行所选 Notebook 的单元格。首次加载 `hfl/chinese-macbert-base` 及评估指标需要联网。
3. 两个示例均以随机种子 42 划分数据，留出 20% 用于验证。训练检查点分别保存在 `cross_checkpoint/` 和 `dual_checkpoint/`。

参考文件共 10,000 行，每行是一个 JSON 对象，字段为 `sentence1`、`sentence2` 和 `label`。文件的 SHA-256 校验值为 `a29da9c4b1d0e89108f8de971aafdbb04cc5d5c856d7ed93c46e902df33c8e22`。
