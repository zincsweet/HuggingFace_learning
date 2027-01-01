# Prompt Tuning 中文对话微调

[训练示例](chatbot_prompt_tuning.ipynb)使用 PEFT 为 `Langboat/bloom-1b4-zh` 配置可训练的虚拟提示词。当前配置用“下面是一段人与机器人的对话。”初始化提示向量。

## 运行准备

沿用 [BitFit 章的共享数据](../01bitfit/README.md)，将 Notebook 工作目录设为 `02prompt-tuning`。第 2 节从 `../data/alpaca_data_zh` 读取数据。请在运行 Notebook 的 Python 环境中安装 PEFT，首次加载模型和分词器需要联网。

## 训练和加载

按顺序运行到第 7 节。默认训练 1 轮，每个设备每批处理 8 条样本，梯度累积 8 步，检查点保存在 `hard_pt_checkpoint/`。

加载时先重新创建基础模型，再将 `PeftModel.from_pretrained` 中的 `checkpoint-419` 替换为本次训练实际保存的目录名，例如在第 100 步保存的 `checkpoint-100`。请确认目录中包含适配器配置和权重。

仓库未附带检查点。第 8 节目前仅有标题，尚未提供生成回复的推理代码。
