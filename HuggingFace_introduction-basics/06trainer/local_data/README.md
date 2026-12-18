# 使用 Trainer 微调酒店评论分类模型

[训练脚本](../upgrade_classification.py)读取 `06trainer/local_data/ChnSentiCorp_htl_all.csv`。如果已完成上一章，将 `05evaluate/local_data` 里的同名文件复制到这里即可。首次运行可按[数据获取说明](../../04Datasets/local_data/README.md)下载 CSV，保留原文件名。评论可能含个人信息，请将原始数据保存在本地。

在 `06trainer` 目录运行 `python upgrade_classification.py`。脚本会加载 `hfl/rbt3`，划出 10% 的数据用于验证，训练 3 轮后计算准确率和 F1，再对一条示例评论进行预测。训练检查点保存在 `checkpoint/`。

脚本默认开启 `bf16=True`。如果硬件不支持 BF16，请改为 `bf16=False`。仅使用 CPU 时，还需将末尾 `pipeline` 的 `device=0` 改为 `device=-1`。
