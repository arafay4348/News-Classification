"""
model.py - The transformer classifier.

  transformer encoder (default roberta-base: 12 layers, 768 dims; any Hugging Face
  encoder works: bert-base-uncased, distilroberta-base, MiniLM ...)
      -> mean pooling  (average of all token vectors = one vector per article)
      -> dropout
      -> linear layer  (hidden size -> number of categories)

During training ALL layers learn (fine-tuning), not only the last linear layer, so
the encoder adapts to our 11 news categories.
"""

import torch
from torch import nn
from transformers import AutoModel


class NewsClassifier(nn.Module):
    def __init__(self, model_name, n_classes, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_classes)

    @staticmethod
    def mean_pool(token_vectors, attention_mask):
        """Average only the real tokens (padding is ignored)."""
        mask = attention_mask.unsqueeze(-1).to(token_vectors.dtype)
        return (token_vectors * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.mean_pool(out.last_hidden_state, attention_mask)
        return self.head(self.dropout(pooled))          # logits: one score per category


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable