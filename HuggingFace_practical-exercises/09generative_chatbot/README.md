# 中文生成式对话机器人

[chatmodel.ipynb](chatmodel.ipynb) 使用中文指令数据微调 `Langboat/bloom-389m-zh`。训练时将提示词部分的标签设为 `-100`，只对回答部分计算损失。

## 准备数据

从 [zyds/transformers-code 的 alpaca_data_zh 目录](https://github.com/zyds/transformers-code/tree/master/02-NLP%20Tasks/16-generative_chatbot/alpaca_data_zh) 下载下列三个原始文件，放在 Notebook 同级的 `alpaca_data_zh` 文件夹中。

```text
09generative_chatbot/
├── chatmodel.ipynb
└── alpaca_data_zh/
    ├── data-00000-of-00001.arrow
    ├── dataset_info.json
    └── state.json
```

## 运行

在 `09generative_chatbot` 目录启动 Jupyter，使用已安装 PyTorch、Transformers、Datasets 和 Accelerate 的环境。第 2 节通过 `Dataset.load_from_disk` 读取上述目录。首次加载分词器和预训练模型需要联网。

第 3 节的训练提示词前缀写作 `Hunman:`，第 8 节的推理前缀写作 `Human:`。从头训练时，建议先把第 3 节的前缀改为 `Human:`，再执行预处理和训练。若复用按原代码训练的权重，可将推理前缀改成训练时的写法。

训练默认运行 2 轮，检查点写入 `generative_checkpoint/`。推理示例默认使用第一张 GPU，仅用 CPU 时将 `pipeline` 的 `device=0` 改为 `device=-1`。
