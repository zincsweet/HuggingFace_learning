# 酒店评论数据

[Datasets 教程](../datasets.ipynb)的本地数据部分和[情感分类脚本](../upgrade_classification.py)都读取 `04Datasets/local_data/ChnSentiCorp_htl_all.csv`。

如果已完成上一章，直接将 `03model/data/ChnSentiCorp_htl_all.csv` 复制到本目录即可。也可以从 [SophonPlus/ChineseNlpCorpus](https://github.com/SophonPlus/ChineseNlpCorpus/blob/master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv) 选择 **Download raw file**，保留原文件名。评论中可能包含个人信息，请将原始数据保存在本地。

在 `04Datasets` 目录打开 Notebook。在线示例需要联网，运行 `save_to_disk` 后会生成 `processed_data` 目录。

运行 `python upgrade_classification.py` 会加载 `hfl/rbt3`，训练 3 轮并对一条酒店评论做预测。若只使用 CPU，请先将脚本末尾 `pipeline` 的 `device=0` 改为 `device=-1`。
