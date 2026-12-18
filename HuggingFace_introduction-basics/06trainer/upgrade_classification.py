import torch
import evaluate
from pathlib import Path
from torch.optim import Adam
from torch.utils.data import DataLoader
from transformers import pipeline
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from transformers import Trainer, TrainingArguments
from datasets import load_dataset

current_dir = Path(__file__).resolve().parent

# 加载本地数据集
data_path = current_dir / "local_data" / "ChnSentiCorp_htl_all.csv"
dataset = load_dataset('csv', data_files=str(data_path), split='train')

# 数据集清理
dataset = dataset.filter(lambda x: x["review"] is not None)

# 数据集划分
datasets = dataset.train_test_split(test_size=0.1)

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained("hfl/rbt3")

# 定义映射函数
def process_function(example):
    tokenized_example = tokenizer(example["review"], max_length=128, truncation=True)
    tokenized_example["labels"] = example["label"]
    return tokenized_example
tokenized_datasets = datasets.map(process_function, batched=True, remove_columns=datasets["train"].column_names)


# 创建模型
model = AutoModelForSequenceClassification.from_pretrained("hfl/rbt3")
if torch.cuda.is_available():
    model = model.cuda()


# 创建验证函数
clf_metrics = evaluate.combine(["accuracy", "f1"])
def eval_metric(eval_predict):
    predictions, labels = eval_predict
    predictions = predictions.argmax(axis=-1)
    return clf_metrics.compute(predictions=predictions, references=labels)


# 创建TrainingArguments
output_path = current_dir / "checkpoint"
train_args = TrainingArguments(
    output_dir=str(output_path),       # 1. 必填：模型保存和日志的路径
    num_train_epochs=3,                # 2. 训练 3 轮（默认也是 3）
    per_device_train_batch_size=16,    # 3. 训练时，每张卡每批塞 16 条数据（显存不够就改小成 8）
    per_device_eval_batch_size=32,     # 4. 验证时，每张卡每批塞 32 条数据（验证不吃梯度，可以大点）
    learning_rate=2e-5,                # 5. 学习率，微调 BERT 类的万能首选值
    logging_steps=50,                  # 6. 每训练 50 步，在控制台打印一次 Loss，让你知道进度
    bf16=True                          # 7. 开启 bf16 混合精度，5060 支持，能提速省显存
)

# 创建Trainer
trainer = Trainer(model=model,
                  args=train_args,
                  train_dataset=tokenized_datasets["train"],
                  eval_dataset=tokenized_datasets["test"],
                  data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                  compute_metrics=eval_metric)


# 模型训练
trainer.train()

# 模型评估
trainer.evaluate()

# 模型预测
trainer.predict(tokenized_datasets["test"])

# 模型预测
sen = "我觉得这家酒店不错，饭很好吃！"
id2label={0:"差评!", 1:"好评!"}
model.config.id2label = id2label
pipe = pipeline("text-classification", model=model, tokenizer=tokenizer, device=0)
print(pipe(sen))