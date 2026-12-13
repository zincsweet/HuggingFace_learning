import gradio as gr
from transformers import *
gr.Interface.from_pipeline(pipeline("text-classification", model = "uer/roberta-base-finetuned-dianping-chinese")).launch()
