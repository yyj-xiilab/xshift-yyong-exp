# coding=utf-8
"""
모델 컴포넌트 모듈
- CosineClassifier: cosine similarity 기반 분류기
- LoRALayer: 파라미터 효율적인 fine-tuning
- CLSAdapter: CLS token을 domain-specific representation으로 변환
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CosineClassifier(nn.Module):
    """Cosine Classification: 더 나은 generalization을 위한 cosine similarity 기반 분류기"""
    def __init__(self, dim=384, num_classes=47, temperature=0.1):
        super(CosineClassifier, self).__init__()
        self.temperature = temperature
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        
    def forward(self, x):
        x_norm = F.normalize(x, dim=1)
        weight_norm = F.normalize(self.weight, dim=1)
        logits = torch.mm(x_norm, weight_norm.t()) / self.temperature
        return logits

class LoRALayer(nn.Module):
    """LoRA (Low-Rank Adaptation): 파라미터 효율적인 fine-tuning"""
    def __init__(self, in_dim, out_dim, rank=16, alpha=32, dropout=0.1):
        super(LoRALayer, self).__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        
    def forward(self, x):
        return self.dropout(self.lora_B(self.lora_A(x))) * self.scaling

class CLSAdapter(nn.Module):
    """CLS Token Adapter: CLS token을 domain-specific representation으로 변환"""
    def __init__(self, dim=384, hidden_dim=128, dropout=0.1):
        super(CLSAdapter, self).__init__()
        
        self.adapter = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
        
        self.layer_norm = nn.LayerNorm(dim)
        
    def forward(self, cls_token):
        residual = cls_token
        adapted = self.adapter(cls_token)
        return self.layer_norm(residual + adapted) 