# 双塔召回与交叉编码器重排

[检索式问答 Notebook](retrieval_bot.ipynb) 使用 [双塔模型](dual_model.py) 把问题编码成向量。FAISS 检索出最相近的 100 个问题，交叉编码器再逐一打分。最高分低于 0.35 时返回未匹配提示，否则返回对应的原始答复。

## 准备问答库

在本章目录下新建 `data` 文件夹。从 [zyds/transformers-code 的课程数据页](https://github.com/zyds/transformers-code/blob/master/02-NLP%20Tasks/13-retrieval_chatbot/law_faq.csv) 选择 **Download raw file**，保存为 `data/law_faq.csv`。参考文件含 18,213 条记录，前两列依次为 `title` 和 `reply`。请将原始问答数据保留在本地。

## 复用第五章的模型

先根据[句对数据说明](../05sentence_similarity/data/README.md)准备训练数据，分别运行[双编码器](../05sentence_similarity/dual_model.ipynb)和[交叉编码器](../05sentence_similarity/cross_model.ipynb)。从下表的每个检查点复制 `config.json` 和 `model.safetensors` 到对应目录。

| 第五章下的检查点 | 本章下的目标目录 |
| --- | --- |
| `dual_checkpoint/checkpoint-1000/` | `dual_checkpoint-1000/` |
| `cross_checkpoint/checkpoint-1500/` | `cross_checkpoint-1500/` |

表中步数对应本示例使用的模型。如果重新训练后步数不同，请选择相应模型的有效检查点，并保持目标目录名与 Notebook 中的加载路径一致。

## 运行

在 `06retrieva_chatbot` 目录启动 Jupyter，使用已安装 PyTorch、Transformers、pandas、tqdm 和 FAISS 的环境，按顺序执行单元格。首次加载 `hfl/chinese-macbert-base` 分词器需要联网。示例默认使用 CUDA，如需在 CPU 上运行，请将两处 `.cuda()` 改为 `.cpu()`。

本示例演示检索流程。返回的内容来自问答库，未经法律准确性或时效性核验。
