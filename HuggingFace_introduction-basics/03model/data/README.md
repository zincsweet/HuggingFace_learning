# 酒店评论分类示例

请在 `03model` 目录启动 Jupyter，两个 Notebook 都从该目录读取相对路径。

1. 先运行 [model.ipynb](../model.ipynb)，从 Hugging Face 加载 `hfl/rbt3` 并保存模型和分词器到本地。
2. 从 [SophonPlus/ChineseNlpCorpus 的数据页面](https://github.com/SophonPlus/ChineseNlpCorpus/blob/master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv) 选择 **Download raw file**，保存到 `03model/data/ChnSentiCorp_htl_all.csv`。已有该文件时可跳过。使用数据前请查看来源说明，避免公开包含个人信息的评论。
3. 运行 [classification_demo.ipynb](../classification_demo.ipynb)。它读取 CSV 的 `label` 和 `review` 两列，划分数据并训练分类模型。

示例使用的 CSV 共 7,766 条记录。可在 `03model` 下用以下命令核对文件。

```bash
python -c "from pathlib import Path; import hashlib; print(hashlib.sha256(Path('data/ChnSentiCorp_htl_all.csv').read_bytes()).hexdigest())"
```

预期 SHA-256 为 `1d414b9c65caf3a836abdb4efded621968502ad3338e1a9d885ae131c86083f0`。
