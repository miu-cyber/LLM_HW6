"""
HW6: GPT-4 Report + Longformer Sentiment Analysis
Description:
1. Uses GPT-4 API to generate brief reports on 2022 ROI for gold and cryptocurrency markets.
2. Uses Longformer for text feature extraction and applies a simple linear classifier to predict sentiment.
3. Outputs sentiment results with confidence in a clean table.
4. Note: The classifier is randomly initialized for demonstration; real predictions require a fine-tuned model.
"""

# ===== Step 1: Import Libraries =====
from openai import OpenAI
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
import os

# ===== Step 2: Initialize GPT-4 Client =====
# Make sure your environment variable OPENAI_API_KEY is set
# Example (Mac/Linux): export OPENAI_API_KEY="sk-xxxx-your-key"
# Example (Windows PowerShell): $env:OPENAI_API_KEY="sk-xxxx-your-key"
client = OpenAI(api_key="")

# ===== Step 3: Define GPT-4 Prompts =====
prompts = {
    "Gold": "Give me a brief report on the return on investment in the gold market in 2022.",
    "Crypto": "Give me a brief report on the return on investment in the cryptocurrency market in 2022."
}

# ===== Step 4: Generate GPT-4 Reports =====
responses = {}
for market, prompt in prompts.items():
    completion = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    responses[market] = completion.choices[0].message.content

# ===== Step 5: Load Longformer for Feature Extraction =====
tokenizer = AutoTokenizer.from_pretrained("allenai/longformer-base-4096")
longformer = AutoModel.from_pretrained("allenai/longformer-base-4096")

# Random 3-class linear classifier (negative, neutral, positive) for demonstration
classifier_weights = torch.randn(768, 3)  # embedding dim -> 3 classes

# ===== Step 6: Define Sentiment Analysis Function =====
def analyze_sentiment(text):
    """
    Extract features using Longformer and predict sentiment.
    Returns label and confidence.
    """
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )
    outputs = longformer(**inputs)
    cls_emb = outputs.last_hidden_state[:, 0, :]  # use [CLS] token
    logits = cls_emb @ classifier_weights
    probs = F.softmax(logits, dim=1)
    label_idx = torch.argmax(probs, dim=1).item()
    labels = ["negative", "neutral", "positive"]
    return labels[label_idx], float(probs[0][label_idx].detach())

# ===== Step 7: Perform Sentiment Analysis =====
results = {}
for market, text in responses.items():
    sentiment, confidence = analyze_sentiment(text)
    results[market] = (sentiment, confidence)

# ===== Step 8: Print Results =====
print("\n=== Sentiment Analysis Results ===")
print(f"{'Market':<12}{'Sentiment':<12}{'Confidence'}")
print("-" * 40)
for market, (sentiment, conf) in results.items():
    print(f"{market:<12}{sentiment:<12}{conf:.2f}")
print("-" * 40)
