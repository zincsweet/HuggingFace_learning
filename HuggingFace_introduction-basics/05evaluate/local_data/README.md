# 评估示例与酒店评论数据

[评估指标教程](../evaluate.ipynb)用示例标签和预测值演示准确率、F1、召回率和精确率，无需下载酒店评论。首次加载评估模块需要联网。若单独运行逐条计算的单元格，请先将首行变量名 `acurracy` 改为 `accuracy`，与后续的 `accuracy.add(...)` 保持一致。

[情感分类脚本](../upgrade_classification.py)需要 `05evaluate/local_data/ChnSentiCorp_htl_all.csv`。可将上一章 `04Datasets/local_data` 中的同名文件复制到这里，或按[上一章的数据获取说明](../../04Datasets/local_data/README.md)下载并保存到本目录。原始评论可能包含个人信息，请保留在本地。

在 `05evaluate` 目录执行 `python upgrade_classification.py`，脚本会加载 `hfl/rbt3` 并训练 3 轮，每轮结束后计算验证集准确率和 F1。仅使用 CPU 时，请先将脚本末尾 `pipeline` 的 `device=0` 改为 `device=-1`。
