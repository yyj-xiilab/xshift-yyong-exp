# coding=utf-8
"""
손실 함수 모듈
- contrastive_loss: 도메인 적응을 위한 contrastive loss
"""

import torch
import torch.nn.functional as F

def contrastive_loss(proj_s, proj_t, temperature=0.1):
    """Contrastive loss for domain adaptation"""
    proj_s = F.normalize(proj_s, dim=1)
    proj_t = F.normalize(proj_t, dim=1)
    sim_matrix = torch.mm(proj_s, proj_t.t()) / temperature
    labels = torch.arange(proj_s.size(0)).to(proj_s.device)
    loss = F.cross_entropy(sim_matrix, labels)
    return loss 