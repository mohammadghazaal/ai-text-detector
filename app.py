"""Gradio demo. Usage: python app.py [--model-path ./saved_model]"""
import argparse

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--model-path", type=str, default="./saved_model")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model_path)
model = AutoModelForSequenceClassification.from_pretrained(args.model_path).eval()


def predict(text: str) -> dict:
    if not text.strip():
        return {"Human": 0.0, "AI-generated": 0.0}
    inputs = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=1)[0]
    return {"Human": float(probs[0]), "AI-generated": float(probs[1])}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=8, placeholder="Paste text to check..."),
    outputs=gr.Label(num_top_classes=2),
    title="AI vs Human Text Detector",
    description="ModernBERT-large + LoRA.",
)

if __name__ == "__main__":
    demo.launch()
