# coding=utf-8
"""
유틸리티 모듈
- AverageMeter: 평균값 계산
- simple_accuracy: 정확도 계산
- count_parameters: 모델 파라미터 수 계산
"""

import torch
import numpy as np

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def simple_accuracy(preds, labels):
    """정확도 계산"""
    return (preds == labels).mean()

def count_parameters(model):
    """모델 파라미터 수 계산"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) 