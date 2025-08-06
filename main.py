# coding=utf-8
from __future__ import absolute_import, division, print_function

import logging
import argparse
import os
import math
import random
import pickle
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import glob
from datetime import timedelta
from collections import defaultdict, Counter

import torch
import torch.distributed as dist
from torch.nn import CrossEntropyLoss
from torch.utils.data import Dataset
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from models.modeling import VisionTransformer, CONFIGS, AdversarialNetwork
from utils.scheduler import WarmupLinearSchedule, WarmupCosineSchedule
from utils.data_utils import get_loader
from utils.dist_util import get_world_size
from utils.transform import get_transform
from utils.utils import visda_acc, get_mask, re_org_img, mix_img

from torchvision import transforms, datasets
from data.data_list_image import ImageList, ImageListIndex, rgb_loader
from models import lossZoo
import networkx as nx
import cv2
import matplotlib.pyplot as plt
import timm
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# ==============================================
# 🎯 CLS Token Fine-tuning: Domain Adaptation
# ==============================================

class CosineClassifier(nn.Module):
    """Cosine Classification: 더 나은 generalization을 위한 cosine similarity 기반 분류기"""
    def __init__(self, dim=384, num_classes=47, temperature=0.1):
        super(CosineClassifier, self).__init__()
        self.temperature = temperature
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        
    def forward(self, x):
        # Normalize input and weight
        x_norm = F.normalize(x, dim=1)
        weight_norm = F.normalize(self.weight, dim=1)
        
        # Cosine similarity
        logits = torch.mm(x_norm, weight_norm.t()) / self.temperature
        return logits

class LoRALayer(nn.Module):
    """LoRA (Low-Rank Adaptation): 파라미터 효율적인 fine-tuning"""
    def __init__(self, in_dim, out_dim, rank=16, alpha=32, dropout=0.1):
        super(LoRALayer, self).__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # Low-rank decomposition
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize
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
        
        # Residual connection
        self.layer_norm = nn.LayerNorm(dim)
        
    def forward(self, cls_token):
        """CLS token을 domain-specific representation으로 변환"""
        residual = cls_token
        adapted = self.adapter(cls_token)
        return self.layer_norm(residual + adapted)

class DINOSmallCLSFinetune(nn.Module):
    """DINO-Small with CLS Token Fine-tuning"""
    def __init__(self, num_classes=47, img_size=256, freeze_backbone=True, use_lora=False, use_cosine=False):
        super(DINOSmallCLSFinetune, self).__init__()
        
        print("🎯 Initializing DINO-Small with CLS Token Fine-tuning...")
        
        # DINO-Small 모델 로드 (backbone만)
        self.dino_model = timm.create_model('vit_small_patch14_dinov2', 
                                           pretrained=True, 
                                           num_classes=0,  # 분류 헤드 제거
                                           img_size=img_size)
        
        # Backbone freeze (선택적)
        if freeze_backbone:
            for param in self.dino_model.parameters():
                param.requires_grad = False
            print("   ✅ Backbone frozen")
        else:
            print("   🔄 Backbone trainable")
        
        # LoRA 적용 (선택적)
        self.use_lora = use_lora
        if use_lora:
            self._apply_lora_to_blocks()
            print("   🔧 LoRA applied to transformer blocks")
        
        # CLS Adapter 추가
        self.cls_adapter = CLSAdapter(dim=384, hidden_dim=128)
        
        # Domain-specific 분류기 (Cosine or Linear)
        if use_cosine:
            self.classifier = CosineClassifier(dim=384, num_classes=num_classes)
            print("   🎯 Cosine Classifier loaded")
        else:
            self.classifier = nn.Linear(384, num_classes)
            print("   🎯 Linear Classifier loaded")
        
        # Contrastive learning을 위한 projection head
        self.projection = nn.Sequential(
            nn.Linear(384, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
        
        print(f"   ✅ CLS Adapter + Classifier loaded: {num_classes} classes")
    
    def _apply_lora_to_blocks(self):
        """Transformer blocks에 LoRA 적용 (단순화된 버전)"""
        # LoRA를 CLS token 처리에만 적용
        self.cls_lora = LoRALayer(384, 384)
        print("   🔧 LoRA applied to CLS token processing only")
        
    def get_cls_token(self, x):
        """DINO에서 CLS token 추출"""
        # DINO의 forward_features 대신 직접 attention 블록 통과
        x = self.dino_model.patch_embed(x)
        x = self.dino_model._pos_embed(x)
        
        # CLS token 추가
        cls_token = self.dino_model.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        
        # Transformer blocks 통과
        for block in self.dino_model.blocks:
            x = block(x)
        
        # CLS token 추출 (첫 번째 토큰)
        cls_token = x[:, 0]  # [B, 384]
        
        # LoRA 적용 (선택적)
        if self.use_lora:
            cls_token = cls_token + self.cls_lora(cls_token)
        
        return cls_token
    

        
    def forward(self, x_s=None, x_t=None, ad_net=None, cp_mask=None, optimal_flag=1):
        """CLS token 중심 forward"""
        
        if x_t is not None:  # Training mode (source + target)
            # Source domain CLS token
            cls_s = self.get_cls_token(x_s)
            cls_s_adapted = self.cls_adapter(cls_s)
            logits_s = self.classifier(cls_s_adapted)
            
            # Target domain CLS token
            cls_t = self.get_cls_token(x_t)
            cls_t_adapted = self.cls_adapter(cls_t)
            logits_t = self.classifier(cls_t_adapted)
            
            # Contrastive learning을 위한 projection
            proj_s = self.projection(cls_s_adapted)
            proj_t = self.projection(cls_t_adapted)
            
            # Dummy values for compatibility
            loss_ad_local = torch.tensor(0.0).to(x_s.device)
            loss_rec = torch.tensor(0.0).to(x_s.device)
            combined_features_s = cls_s_adapted.unsqueeze(1)  # [B, 1, 384]
            combined_features_t = cls_t_adapted.unsqueeze(1)  # [B, 1, 384]
            current_cp_mask = torch.eye(325).to(x_s.device)
            
            return (logits_s, logits_t, loss_ad_local, loss_rec, 
                   combined_features_s, combined_features_t, current_cp_mask, proj_s, proj_t)
                   
        else:  # Inference mode (only source)
            cls = self.get_cls_token(x_s)
            cls_adapted = self.cls_adapter(cls)
            logits = self.classifier(cls_adapted)
            current_cp_mask = torch.eye(325).to(x_s.device)
            
            return logits, None, None, current_cp_mask

def extract_label_from_filename(filename):
    """파일명에서 라벨 추출: a_train_05531_meta_v1.png -> 'train'"""
    try:
        label = filename.split('_')[1]
        return label
    except Exception as e:
        print(f"⚠️ 라벨 추출 실패: {filename}, 오류: {e}")
        return "unknown"

def extract_label_from_path(file_path):
    """경로에서 라벨 추출: /path/to/Pickup truck/image.png -> 'Pickup truck'"""
    try:
        # 폴더명이 라벨
        folder_name = os.path.basename(os.path.dirname(file_path))
        return folder_name
    except Exception as e:
        print(f"⚠️ 경로에서 라벨 추출 실패: {file_path}, 오류: {e}")
        return "unknown"

def get_png_files_from_directory(directory):
    """디렉토리에서 모든 PNG 파일 경로를 가져옴"""
    pattern = os.path.join(directory, "*.png")
    return glob.glob(pattern)

def get_image_files_from_directory(directory):
    """디렉토리에서 모든 이미지 파일 경로를 가져옴 (재귀적 검색)"""
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    all_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                all_files.append(os.path.join(root, file))
    return all_files

class FilenameBasedDataset(Dataset):
    """파일명 기반 데이터셋"""
    def __init__(self, image_paths, labels, transform=None, mode='source'):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.mode = mode
        
    def __len__(self):
        return len(self.image_paths)
        
    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(path).convert('RGB')
        except Exception as e:
            print(f"⚠️ 이미지 로드 실패: {path}, 오류: {e}")
            image = Image.new('RGB', (256, 256), color='gray')
            
        if self.transform:
            image = self.transform(image)
            
        if self.mode == 'target':
            return image, label, idx
        else:
            return image, label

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
    return (preds == labels).mean()

def save_model(args, model, prefix_saved_mode, is_adv=False):
    """모델 저장"""
    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    model_to_save = model.module if hasattr(model, 'module') else model
    model_checkpoint = os.path.join(output_dir, "%s_checkpoint.bin" % prefix_saved_mode)
    torch.save(model_to_save.state_dict(), model_checkpoint)
    logger.info("Saved model checkpoint to [DIR: %s]", args.output_dir)

def count_parameters(model):
    """모델 파라미터 수 계산"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def analyze_cls_tokens(model, dataloader, device, num_samples=100):
    """CLS token 분석: t-SNE, cosine similarity 등"""
    model.eval()
    cls_tokens = []
    labels = []
    
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_samples // dataloader.batch_size:
                break
            batch = tuple(t.to(device) for t in batch)
            x, y = batch[0], batch[1]
            
            # CLS token 추출
            cls_token = model.get_cls_token(x)
            cls_tokens.append(cls_token.cpu())
            labels.append(y.cpu())
    
    cls_tokens = torch.cat(cls_tokens, dim=0)
    labels = torch.cat(labels, dim=0)
    
    # Cosine similarity 계산
    cls_norm = F.normalize(cls_tokens, dim=1)
    similarity_matrix = torch.mm(cls_norm, cls_norm.t())
    
    return {
        'cls_tokens': cls_tokens,
        'labels': labels,
        'similarity_matrix': similarity_matrix
    }

def plot_training_comparison(results_dict, save_path='training_comparison.png'):
    """다양한 실험 결과 비교 플롯"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Accuracy 비교
    for exp_name, results in results_dict.items():
        axes[0, 0].plot(results['steps'], results['accuracies'], label=exp_name, marker='o')
    axes[0, 0].set_title('Validation Accuracy Comparison')
    axes[0, 0].set_xlabel('Steps')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Loss 비교
    for exp_name, results in results_dict.items():
        axes[0, 1].plot(results['steps'], results['losses'], label=exp_name, marker='s')
    axes[0, 1].set_title('Training Loss Comparison')
    axes[0, 1].set_xlabel('Steps')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Parameter count 비교
    param_counts = [results['param_count'] for results in results_dict.values()]
    exp_names = list(results_dict.keys())
    axes[1, 0].bar(exp_names, param_counts)
    axes[1, 0].set_title('Trainable Parameters Comparison')
    axes[1, 0].set_ylabel('Parameter Count')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Best accuracy 비교
    best_accs = [max(results['accuracies']) for results in results_dict.values()]
    axes[1, 1].bar(exp_names, best_accs)
    axes[1, 1].set_title('Best Accuracy Comparison')
    axes[1, 1].set_ylabel('Best Accuracy')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return fig

def set_seed(args):
    """시드 설정"""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

def setup_cls_finetune_model(args, prefix_saved_mode):
    """CLS Fine-tuning 모델 설정"""
    # 데이터셋 경로 설정
    source_dir = "/DATA_17/VM_team/Dataset/LVM_Datasets/LVM_ori/SDXL_meta_v1/images"  # Source (합성 데이터)
    target_train_dir = "/DATA/yyj/WACV2025-FFTAT/data/fixed_augmented_100"  # Target Train (증강된 실제 데이터)
    target_test_dir = "/DATA/yyj/WACV2025-FFTAT/data/fixed_test_rest"  # Target Test (원본 실제 데이터)
    
    print("🎯 CLS Token Fine-tuning: Domain Adaptation with Fixed Dataset...")
    
    # 1. Source 데이터 수집 (합성 데이터)
    source_paths = get_png_files_from_directory(source_dir)
    source_labels = [extract_label_from_filename(os.path.basename(p)) for p in source_paths]
    print(f"   SDXL_meta_v1 (source): {len(source_paths)} images")
    
    # 2. Target Train 데이터 수집 (증강된 실제 데이터)
    target_train_paths = get_image_files_from_directory(target_train_dir)
    target_train_labels = [extract_label_from_path(p) for p in target_train_paths]
    print(f"   fixed_augmented_100 (target train): {len(target_train_paths)} images")
    
    # 3. Target Test 데이터 수집 (원본 실제 데이터)
    target_test_paths = get_image_files_from_directory(target_test_dir)
    target_test_labels = [extract_label_from_path(p) for p in target_test_paths]
    print(f"   fixed_test_rest (target test): {len(target_test_paths)} images")
    
    # 4. 전체 클래스 목록 및 매핑 생성 (리더님 방식)
    all_labels = source_labels + target_train_labels + target_test_labels
    unique_classes = sorted(list(set(all_labels)))  # 오름차순 소팅
    class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}  # 라벨명 → 아이디
    idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}      # 아이디 → 라벨명
    
    # === 라벨명과 인덱스 매핑 출력 ===
    print("\n[라벨명 ↔ 인덱스 매핑]")
    for cls, idx in class_to_idx.items():
        print(f"라벨명: {cls:15s} → 인덱스: {idx}")
    
    # 5. 라벨을 인덱스로 변환
    source_labels = [class_to_idx[label] for label in source_labels]
    target_train_labels = [class_to_idx.get(label, -1) for label in target_train_labels]
    target_test_labels = [class_to_idx.get(label, -1) for label in target_test_labels]
    
    # 6. 유효한 데이터만 필터링
    filtered_source_paths = []
    filtered_source_labels = []
    for path, label in zip(source_paths, source_labels):
        if label != -1:
            filtered_source_paths.append(path)
            filtered_source_labels.append(label)
    
    filtered_target_train_paths = []
    filtered_target_train_labels = []
    for path, label in zip(target_train_paths, target_train_labels):
        if label != -1:
            filtered_target_train_paths.append(path)
            filtered_target_train_labels.append(label)
    
    filtered_target_test_paths = []
    filtered_target_test_labels = []
    for path, label in zip(target_test_paths, target_test_labels):
        if label != -1:
            filtered_target_test_paths.append(path)
            filtered_target_test_labels.append(label)
    
    print(f"   필터링된 Source: {len(filtered_source_paths)} images")
    print(f"   필터링된 Target Train: {len(filtered_target_train_paths)} images")
    print(f"   필터링된 Target Test: {len(filtered_target_test_paths)} images")
    
    # 7. 유효성 검사
    invalid_source = [i for i, l in enumerate(filtered_source_labels) if l not in idx_to_class]
    invalid_target_train = [i for i, l in enumerate(filtered_target_train_labels) if l not in idx_to_class]
    invalid_target_test = [i for i, l in enumerate(filtered_target_test_labels) if l not in idx_to_class]
    
    if invalid_source:
        print(f"[경고] Source 데이터 중 매핑 안된 라벨 인덱스 존재! (총 {len(invalid_source)}개)")
    else:
        print("[확인] Source 데이터 라벨 매핑 모두 정상.")
    
    if invalid_target_train:
        print(f"[경고] Target Train 데이터 중 매핑 안된 라벨 인덱스 존재! (총 {len(invalid_target_train)}개)")
    else:
        print("[확인] Target Train 데이터 라벨 매핑 모두 정상.")
    
    if invalid_target_test:
        print(f"[경고] Target Test 데이터 중 매핑 안된 라벨 인덱스 존재! (총 {len(invalid_target_test)}개)")
    else:
        print("[확인] Target Test 데이터 라벨 매핑 모두 정상.")
    
    # 8. args 업데이트
    args.num_classes = len(unique_classes)
    
    # 8. CLS Fine-tuning 모델 설정 (옵션 추가)
    use_lora = getattr(args, 'use_lora', False)
    use_cosine = getattr(args, 'use_cosine', False)
    
    model = DINOSmallCLSFinetune(
        num_classes=args.num_classes, 
        img_size=args.img_size,
        use_lora=use_lora,
        use_cosine=use_cosine
    )
    
    # 9. 파라미터 수 출력
    total_params = count_parameters(model)
    print(f"   🎯 Trainable Parameters: {total_params:,}")
    
    # 10. 체크포인트 정리
    best_acc = 0
    best_model = None
    if(not os.path.exists('./output/'+args.dataset)):
        os.makedirs('./output/'+args.dataset)
        
    for file in os.listdir('./output/'+args.dataset):
        if(prefix_saved_mode in file and 'checkpoint' in file ):
            try:
                acc = float(file.split('_')[4])
                if acc > best_acc:
                    best_acc = acc
                    best_model = file
            except:
                continue
    
    if best_model is not None:
        print(f"   🏆 Best checkpoint found: {best_model} (Acc: {best_acc:.4f})")
        checkpoint = torch.load('./output/'+args.dataset+'/'+best_model, map_location='cpu')
        model.load_state_dict(checkpoint, strict=False)
    else:
        print("   🆕 No checkpoint found, starting from scratch")
    
    return model, {
        'synthetic_paths': filtered_source_paths,
        'synthetic_labels': filtered_source_labels,
        'target_train_paths': filtered_target_train_paths,
        'target_train_labels': filtered_target_train_labels,
        'target_test_paths': filtered_target_test_paths,
        'target_test_labels': filtered_target_test_labels,
        'num_classes': args.num_classes
    }

def contrastive_loss(proj_s, proj_t, temperature=0.1):
    """Contrastive loss for domain adaptation"""
    # Normalize projections
    proj_s = F.normalize(proj_s, dim=1)
    proj_t = F.normalize(proj_t, dim=1)
    
    # Similarity matrix
    sim_matrix = torch.mm(proj_s, proj_t.t()) / temperature
    
    # Positive pairs (same class, different domain)
    # For simplicity, we use all pairs as positive
    labels = torch.arange(proj_s.size(0)).to(proj_s.device)
    
    loss = F.cross_entropy(sim_matrix, labels)
    return loss

def calculate_train_accuracy(args, model, source_loader, target_loader):
    """Train accuracy 계산"""
    model.eval()
    all_preds_s, all_label_s = [], []
    all_preds_t, all_label_t = [], []
    
    with torch.no_grad():
        # Source accuracy
        for step, batch in enumerate(source_loader):
            if step >= 10:  # 최대 10 배치만 계산 (속도 향상)
                break
            batch = tuple(t.to(args.device) for t in batch)
            x, y = batch[0], batch[1]
            
            logits, _, _, _ = model(x_s=x)
            
            if len(all_preds_s) == 0:
                all_preds_s = logits.detach().cpu().numpy()
                all_label_s = y.detach().cpu().numpy()
            else:
                all_preds_s = np.append(all_preds_s, logits.detach().cpu().numpy(), axis=0)
                all_label_s = np.append(all_label_s, y.detach().cpu().numpy(), axis=0)
        
        # Target accuracy
        for step, batch in enumerate(target_loader):
            if step >= 10:  # 최대 10 배치만 계산 (속도 향상)
                break
            batch = tuple(t.to(args.device) for t in batch)
            x, y, _ = batch[0], batch[1], batch[2]
            
            logits, _, _, _ = model(x_s=x)
            
            if len(all_preds_t) == 0:
                all_preds_t = logits.detach().cpu().numpy()
                all_label_t = y.detach().cpu().numpy()
            else:
                all_preds_t = np.append(all_preds_t, logits.detach().cpu().numpy(), axis=0)
                all_label_t = np.append(all_label_t, y.detach().cpu().numpy(), axis=0)
    
    all_preds_s = np.argmax(all_preds_s, axis=1)
    all_preds_t = np.argmax(all_preds_t, axis=1)
    
    train_acc_s = simple_accuracy(all_preds_s, all_label_s)
    train_acc_t = simple_accuracy(all_preds_t, all_label_t)
    
    return train_acc_s, train_acc_t

def valid_cls_finetune(args, model, writer, test_loader, global_step, cp_mask, ad_net, prefix_saved_mode, best_acc):
    """CLS Fine-tuning 검증"""
    model.eval()
    all_preds, all_label = [], []
    losses = AverageMeter()
    
    with torch.no_grad():
        for step, batch in enumerate(tqdm(test_loader, desc="Validating...")):
            batch = tuple(t.to(args.device) for t in batch)
            x, y = batch[0], batch[1]
            
            logits, _, _, _ = model(x_s=x)
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, args.num_classes), y.view(-1))
            
            losses.update(loss.item())
            
            if len(all_preds) == 0:
                all_preds = logits.detach().cpu().numpy()
                all_label = y.detach().cpu().numpy()
            else:
                all_preds = np.append(all_preds, logits.detach().cpu().numpy(), axis=0)
                all_label = np.append(all_label, y.detach().cpu().numpy(), axis=0)
    
    all_preds = np.argmax(all_preds, axis=1)
    accuracy = simple_accuracy(all_preds, all_label)
    
    if args.local_rank in [-1, 0]:
        writer.add_scalar("valid/loss", scalar_value=losses.avg, global_step=global_step)
        writer.add_scalar("valid/accuracy", scalar_value=accuracy, global_step=global_step)
        
        print(f"\n")
        print(f"🎯 CLS Fine-tuning Validation Results of: {prefix_saved_mode}")
        print(f"Global Steps: {global_step}")
        print(f"Valid Loss: {losses.avg:.5f}")
        print(f"Valid Accuracy: {accuracy:.5f}")
        print(f"🏆 Best Accuracy: {best_acc:.5f}")
        print(f"Current Best element-wise acc: ")
    
    return accuracy, ''

def train_cls_finetune(args, model, cp_mask, prefix_saved_mode, data_info):
    """CLS Fine-tuning 학습"""
    # TensorBoard writer
    if args.local_rank in [-1, 0]:
        writer = SummaryWriter(log_dir=f"./runs/{prefix_saved_mode}")
    else:
        writer = None
    
    # Data loaders
    transform_source = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # DINO normalization
    ])
    
    transform_target = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # DINO normalization
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.CenterCrop((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # DINO normalization
    ])
    
    source_loader = torch.utils.data.DataLoader(
        FilenameBasedDataset(data_info['synthetic_paths'], data_info['synthetic_labels'], 
                            transform=transform_source, mode='source'),
        batch_size=args.train_batch_size, shuffle=True, num_workers=4)
    
    target_loader = torch.utils.data.DataLoader(
        FilenameBasedDataset(data_info['target_train_paths'], data_info['target_train_labels'], 
                            transform=transform_target, mode='target'),
        batch_size=args.train_batch_size, shuffle=True, num_workers=4)

    test_loader = torch.utils.data.DataLoader(
        FilenameBasedDataset(data_info['target_test_paths'], data_info['target_test_labels'], 
                            transform=transform_test, mode='source'),
        batch_size=args.eval_batch_size, shuffle=False, num_workers=4)
    
    # Optimizer (CLS adapter와 classifier만 학습)
    trainable_params = []
    for name, param in model.named_parameters():
        if 'cls_adapter' in name or 'classifier' in name or 'projection' in name:
            trainable_params.append(param)
            print(f"   🎯 Trainable: {name}")
        else:
            param.requires_grad = False
            print(f"   ❄️ Frozen: {name}")
    
    optimizer = torch.optim.AdamW(trainable_params,
                                lr=args.learning_rate,
                                weight_decay=0.01)
    
    t_total = args.num_steps
    if args.decay_type == "cosine":
        scheduler = WarmupCosineSchedule(optimizer, warmup_steps=args.warmup_steps, t_total=t_total)
    else:
        scheduler = WarmupLinearSchedule(optimizer, warmup_steps=args.warmup_steps, t_total=t_total)
        
    model.zero_grad()
        
    set_seed(args)
    losses = AverageMeter()
    
    # 기존 체크포인트에서 best_acc 복원
    best_acc = 0
    if(not os.path.exists('./output/'+args.dataset)):
        os.makedirs('./output/'+args.dataset)
        
    for file in os.listdir('./output/'+args.dataset):
        if(prefix_saved_mode in file and 'checkpoint' in file ):
            try:
                acc = float(file.split('_')[4])
                if acc > best_acc:
                    best_acc = acc
            except:
                continue
    
    print(f"🎯 Starting CLS Token Fine-tuning...")
    print(f"   Source: Synthetic ({len(source_loader)} batches, {len(data_info['synthetic_paths'])} images)")
    print(f"   Target Train: Fixed Augmented ({len(target_loader)} batches, {len(data_info['target_train_paths'])} images)")
    print(f"   Target Test: Fixed Rest ({len(data_info['target_test_paths'])} images)")
    print(f"   Classes: {data_info['num_classes']}")
    print(f"   🏆 Best accuracy so far: {best_acc:.4f}")

    len_source = len(source_loader)
    len_target = len(target_loader)            

    for global_step in range(1, t_total):
        model.train()

        if (global_step-1) % (len_source-1) == 0:
            iter_source = iter(source_loader)    
        if (global_step-1) % (len_target-1) == 0:
            iter_target = iter(target_loader)
        
        data_source = next(iter_source)
        data_target = next(iter_target)

        x_s, y_s = tuple(t.to(args.device) for t in data_source)
        x_t, y_t, index_t = tuple(t.to(args.device) for t in data_target)
        
        # CLS Fine-tuning forward pass
        logits_s, logits_t, loss_ad_local, loss_rec, x_s_feat, x_t_feat, temp_mask, proj_s, proj_t = model(
            x_s=x_s, x_t=x_t, ad_net=None, cp_mask=cp_mask, optimal_flag=args.optimal)

        # Classification loss
        loss_fct = CrossEntropyLoss()
        loss_clc_s = loss_fct(logits_s.view(-1, args.num_classes), y_s.view(-1))
        loss_clc_t = loss_fct(logits_t.view(-1, args.num_classes), y_t.view(-1))
        
        # Contrastive loss for domain adaptation
        loss_contrastive = contrastive_loss(proj_s, proj_t, temperature=0.1)
        
        # Combined loss
        loss = loss_clc_s + loss_clc_t + 0.1 * loss_contrastive  # Contrastive loss weight: 0.1
            
        loss.backward()

        # 그래디언트 클리핑
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        
        if args.local_rank in [-1, 0] and writer is not None:
            writer.add_scalar("train/loss", scalar_value=loss.item(), global_step=global_step)
            writer.add_scalar("train/loss_clc_s", scalar_value=loss_clc_s.item(), global_step=global_step)
            writer.add_scalar("train/loss_clc_t", scalar_value=loss_clc_t.item(), global_step=global_step)
            writer.add_scalar("train/loss_contrastive", scalar_value=loss_contrastive.item(), global_step=global_step)
            writer.add_scalar("train/lr", scalar_value=scheduler.get_last_lr()[0], global_step=global_step)
        
        if global_step % args.eval_every == 0 and args.local_rank in [-1, 0] and writer is not None:
            # Train accuracy 계산
            train_acc_s, train_acc_t = calculate_train_accuracy(args, model, source_loader, target_loader)
            
            # Validation accuracy 계산
            accuracy, classWise_acc = valid_cls_finetune(args, model, writer, test_loader, global_step, cp_mask, None, prefix_saved_mode, best_acc)
            
            # Train accuracy 출력
            print(f"📊 Train Source Acc: {train_acc_s:.5f}, Train Target Acc: {train_acc_t:.5f}")
            
            if best_acc < accuracy:
                best_acc = accuracy
                print(f"   🎉 New best accuracy: {best_acc:.4f}")

                save_model(args, model, prefix_saved_mode +str(best_acc) +'_')
                for file in os.listdir('./output/'+args.dataset):
                    if(prefix_saved_mode in file and 'checkpoint' in file ):
                        try:
                            if(best_acc > float(file.split('_')[4] ) ):
                                os.remove('./output/'+args.dataset+'/'+file)
                        except:
                            continue

def main():
    parser = argparse.ArgumentParser()
    # Required parameters
    parser.add_argument("--name", required=True, type=str, help="Name of this run. Used for monitoring.")
    parser.add_argument("--dataset", choices=["leader_filename_47class"], default="leader_filename_47class", help="Which downstream task.")
    parser.add_argument("--model_type", choices=["ViT-B_16", "ViT-B_32", "ViT-L_16", "ViT-L_32", "ViT-H_14", "R50-ViT-B_16"],
                        default="ViT-B_16", help="Which variant to use.")
    parser.add_argument("--pretrained_dir", type=str, default="checkpoint/imagenet21k_ViT-B_16.npz",
                        help="Where to search for pretrained ViT models.")
    parser.add_argument("--output_dir", default="./output", type=str,
                        help="The output directory where checkpoints will be written.")
    parser.add_argument("--img_size", default=256, type=int,
                        help="Resolution size")
    parser.add_argument("--train_batch_size", default=4, type=int,
                        help="Total batch size for training.")
    parser.add_argument("--eval_batch_size", default=8, type=int,
                        help="Total batch size for eval.")
    parser.add_argument("--eval_every", default=100, type=int,
                        help="Run prediction on validation set every so many steps."
                             "Will always run one evaluation at the end of training.")
    parser.add_argument("--learning_rate", default=3e-2, type=float,
                        help="The initial learning rate for SGD.")
    parser.add_argument("--num_steps", default=5000, type=int,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--decay_type", choices=["cosine", "linear"], default="cosine",
                        help="How to decay the learning rate.")
    parser.add_argument("--warmup_steps", default=500, type=int,
                        help="Step of training to perform learning rate warmup for.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="local_rank for distributed training on gpus")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument("--fp16", action='store_true',
                        help="Whether to use 16-bit float precision instead of 32-bit")
    parser.add_argument("--fp16_opt_level", type=str, default='O1',
                        choices=['O0', 'O1', 'O2'],
                        help="For fp16: Apex AMP optimization level selected in ['O0', 'O1', 'O2']."
                             "See details at https://nvidia.github.io/apex/amp.html")
    parser.add_argument("--loss_scale", type=float, default=0,
                        help="Loss scaling to improve fp16 numeric stability. Only used when fp16 is set to True.\n"
                             "0 (default value): dynamic loss scaling. Positive power of 2: static loss scaling value.\n")
    parser.add_argument("--saved_model_name", type=str, default='',
                        help="saved model name")
    parser.add_argument("--beta", default=0.1, type=float,
                        help="beta")
    parser.add_argument("--gamma", default=0.2, type=float,
                        help="gamma")
    parser.add_argument("--theta", default=0.1, type=float,
                        help="theta")
    parser.add_argument("--use_im", action='store_true',
                        help="use_im")
    parser.add_argument("--use_cp", action='store_true',
                        help="use_cp")
    parser.add_argument("--optimal", default=1, type=int,
                        help="optimal")
    parser.add_argument("--gpu_id", default=0, type=int,
                        help="gpu_id")
    parser.add_argument("--use_lora", action='store_true',
                        help="Use LoRA for parameter efficient fine-tuning")
    parser.add_argument("--use_cosine", action='store_true',
                        help="Use cosine classification instead of linear")
    parser.add_argument("--lora_rank", default=16, type=int,
                        help="LoRA rank for low-rank adaptation")
    parser.add_argument("--lora_alpha", default=32, type=int,
                        help="LoRA alpha scaling factor")
    parser.add_argument("--no_cuda", action='store_true',
                        help="Avoid using CUDA when available")
    parser.add_argument("--weight_decay", default=0.01, type=float,
                        help="Weight decay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--logging_steps", type=int, default=50,
                        help="Log every X updates steps.")
    parser.add_argument("--save_steps", type=int, default=1000,
                        help="Save checkpoint every X updates steps.")
    parser.add_argument("--evaluate_during_training", action='store_true',
                        help="Rul evaluation during training at each logging step.")
    parser.add_argument("--num_train_epochs", default=3.0, type=float,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--max_steps", default=-1, type=int,
                        help="If > 0: set total number of training steps to perform. Override num_train_epochs.")
    args = parser.parse_args()

    # Setup CUDA, GPU & distributed training
    if args.local_rank == -1 or args.no_cuda:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        args.n_gpu = torch.cuda.device_count()
    else:  # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend='nccl')
        args.n_gpu = 1
    args.device = device

    # Setup logging
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                        datefmt='%m/%d/%Y %H:%M:%S',
                        level=logging.INFO if args.local_rank in [-1, 0] else logging.WARNING)
    logger.warning("Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
                    args.local_rank, device, args.n_gpu, bool(args.local_rank != -1), args.fp16)

    set_seed(args)

    # Model & Tokenizer Setup
    model, data_info = setup_cls_finetune_model(args, args.name)
    model.to(args.device)

    # Multi-GPU training
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # Distributed training
    if args.local_rank != -1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank], output_device=args.local_rank,
                                                          find_unused_parameters=True)

    # Dummy cp_mask for compatibility
    cp_mask = torch.eye(325).to(args.device)

    logger.info("***** Running CLS Token Fine-tuning *****")
    logger.info(f"  Model: DINO-Small with CLS Adapter")
    logger.info(f"  LoRA: {args.use_lora}")
    logger.info(f"  Cosine Classification: {args.use_cosine}")
    logger.info(f"  Classes: {data_info['num_classes']}")
    logger.info(f"  Source images: {len(data_info['synthetic_paths'])}")
    logger.info(f"  Target images: {len(data_info['target_train_paths'])}")

    # Start training
    train_cls_finetune(args, model, cp_mask, args.name, data_info)

if __name__ == "__main__":
    main() 




####명령어
####python main_leader47_cls_finetune.py --name cls_lora_cosine --dataset leader_filename_47class --use_lora --use_cosine --lora_rank 8 --lora_alpha 16