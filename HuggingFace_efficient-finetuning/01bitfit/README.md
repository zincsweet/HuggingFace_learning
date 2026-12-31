# BitFit 中文对话微调

[chatbot_bitfit.ipynb](chatbot_bitfit.ipynb) 使用 `Langboat/bloom-1b4-zh` 做中文指令微调。BitFit 步骤冻结名称中不含 `bias` 的参数，只更新偏置项。

## 准备数据

如果已运行实战篇第九章，请将该章的 `alpaca_data_zh` 文件夹复制到高效微调篇的 `data` 目录。首次使用可按[第九章的数据获取说明](../../HuggingFace_practical-exercises/09generative_chatbot/README.md)下载三个文件，并按下面的结构放置。

```text
HuggingFace_efficient-finetuning/
├── 01bitfit/
│   └── chatbot_bitfit.ipynb
└── data/
    └── alpaca_data_zh/
        ├── data-00000-of-00001.arrow
        ├── dataset_info.json
        └── state.json
```

## 运行

将 Notebook 的工作目录设为 `01bitfit`，按顺序执行单元格。第一个步骤会打印数据路径，请确认它指向上图的共享目录。首次加载模型和分词器需要联网。

在创建 Trainer 之前运行 BitFit 单元格。示例训练 1 轮，每个设备每批处理 4 条样本，累积 8 步梯度再更新参数。检查点保存在 `01bitfit/bitfit_checkpoint/`。推理代码使用 CUDA 和第一个 GPU。
