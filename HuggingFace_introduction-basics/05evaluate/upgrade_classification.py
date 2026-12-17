from pathlib import Path

import torch
import evaluate
from torch.optim import Adam
from torch.utils.data import DataLoader
from transformers import pipeline
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from datasets import load_dataset

# 加载本地数据集
current_dir = Path(__file__).resolve().parent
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

# 提取训练、验证集
train_set, valid_set = tokenized_datasets["train"], tokenized_datasets["test"]

# 将数据loader成batch
train_loader = DataLoader(train_set, batch_size=32, shuffle=True, collate_fn=DataCollatorWithPadding(tokenizer=tokenizer))
valid_loader = DataLoader(valid_set, batch_size=32, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer=tokenizer))
# print(next(iter(train_loader)))

# 创建模型和优化器
model = AutoModelForSequenceClassification.from_pretrained("hfl/rbt3")
if torch.cuda.is_available():
    model = model.cuda()

optimizer = Adam(model.parameters(), lr=2e-5)

# 训练与验证
clf_metrics = evaluate.combine(["accuracy", "f1"])

def evalue():
    model.eval()
    with torch.inference_mode():
        for batch in valid_loader:
            if torch.cuda.is_available():
                batch = {k: v.cuda() for k,v in batch.items()}
            output = model(**batch)
            pred = torch.argmax(output.logits, dim=-1)
            clf_metrics.add_batch(predictions=pred.long(), references=batch["labels"].long())
    return clf_metrics.compute()


def train(epoch=3, log_step=100):
    global_step=0
    for ep in range(epoch):
        model.train()
        for batch in train_loader:
            if torch.cuda.is_available():
                batch = {k: v.cuda() for k,v in batch.items()}
            optimizer.zero_grad()
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            if global_step % log_step == 0:
                print(f"epoch:{ep}, global_step:{global_step}, loss:{output.loss.item()}")
            global_step += 1
        clf = evalue()
        print(f"epoch:{ep}, {clf}")

# 模型训练
train()

# 模型预测
sen = "我觉得这家酒店不错，饭很好吃！"
id2label={0:"差评!", 1:"好评!"}
model.config.id2label = id2label
pipe = pipeline("text-classification", model=model, tokenizer=tokenizer, device=0)
print(pipe(sen))