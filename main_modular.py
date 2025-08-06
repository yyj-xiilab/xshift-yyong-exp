# coding=utf-8
"""
🎯 CLS Token Fine-tuning: Domain Adaptation (Modular Version)
- 목적: DINOv2 백본 기반 이미지 분류 실험
- 구조: 모듈화된 코드 (modules 폴더 사용)
- 실행: python main_modular.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
import os
import random
import numpy as np

# 모듈 import
from modules.models import DINOSmallCLSFinetune
from modules.losses import contrastive_loss
from modules.datasets import (extract_label_from_filename, extract_label_from_path, 
                             get_png_files_from_directory, get_image_files_from_directory,
                             FilenameBasedDataset)
from modules.utils import simple_accuracy, count_parameters
from modules.scheduler import WarmupCosineSchedule

# ===================== 하드코딩된 설정 =====================
# 하이퍼파라미터
BATCH_SIZE = 4
NUM_EPOCHS = 100
LEARNING_RATE = 3e-2
IMG_SIZE = 256
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 데이터 경로
SOURCE_DIR = "/DATA_17/VM_team/Dataset/LVM_Datasets/LVM_ori/SDXL_meta_v1/images"
TARGET_TRAIN_DIR = "/DATA/yyj/WACV2025-FFTAT/data/fixed_augmented_100"
TARGET_TEST_DIR = "/DATA/yyj/WACV2025-FFTAT/data/fixed_test_rest"

# 모델 설정
USE_LORA = True
USE_COSINE = True
FREEZE_BACKBONE = True

print(f"🎯 CLS Token Fine-tuning 시작...")
print(f"   Device: {DEVICE}")
print(f"   Batch Size: {BATCH_SIZE}")
print(f"   Learning Rate: {LEARNING_RATE}")
print(f"   LoRA: {USE_LORA}")
print(f"   Cosine Classifier: {USE_COSINE}")

# ===================== 데이터 로딩 =====================
print("📊 데이터 로딩 중...")

# 1. Source 데이터 수집 (합성 데이터)
source_paths = get_png_files_from_directory(SOURCE_DIR)
source_labels = [extract_label_from_filename(os.path.basename(p)) for p in source_paths]
print(f"   SDXL_meta_v1 (source): {len(source_paths)} images")

# 2. Target Train 데이터 수집 (증강된 실제 데이터)
target_train_paths = get_image_files_from_directory(TARGET_TRAIN_DIR)
target_train_labels = [extract_label_from_path(p) for p in target_train_paths]
print(f"   fixed_augmented_100 (target train): {len(target_train_paths)} images")

# 3. Target Test 데이터 수집 (원본 실제 데이터)
target_test_paths = get_image_files_from_directory(TARGET_TEST_DIR)
target_test_labels = [extract_label_from_path(p) for p in target_test_paths]
print(f"   fixed_test_rest (target test): {len(target_test_paths)} images")

# 4. 전체 클래스 목록 및 매핑 생성
all_labels = source_labels + target_train_labels + target_test_labels
unique_classes = sorted(list(set(all_labels)))
class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}

print(f"\n[라벨명 ↔ 인덱스 매핑]")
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

# ===================== 데이터 전처리 =====================
transform_source = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_target = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_test = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.CenterCrop((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ===================== 데이터로더 생성 =====================
source_dataset = FilenameBasedDataset(filtered_source_paths, filtered_source_labels, 
                                    transform=transform_source, mode='source', img_size=IMG_SIZE)
target_train_dataset = FilenameBasedDataset(filtered_target_train_paths, filtered_target_train_labels, 
                                          transform=transform_target, mode='target', img_size=IMG_SIZE)
target_test_dataset = FilenameBasedDataset(filtered_target_test_paths, filtered_target_test_labels, 
                                         transform=transform_test, mode='source', img_size=IMG_SIZE)

source_loader = DataLoader(source_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
target_loader = DataLoader(target_train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
test_loader = DataLoader(target_test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

# ===================== 모델 생성 =====================
num_classes = len(unique_classes)
model = DINOSmallCLSFinetune(
    num_classes=num_classes, 
    img_size=IMG_SIZE,
    freeze_backbone=FREEZE_BACKBONE,
    use_lora=USE_LORA,
    use_cosine=USE_COSINE
).to(DEVICE)

# ===================== 옵티마이저 설정 =====================
trainable_params = []
for name, param in model.named_parameters():
    if 'cls_adapter' in name or 'classifier' in name or 'projection' in name:
        trainable_params.append(param)
        print(f"   🎯 Trainable: {name}")
    else:
        param.requires_grad = False
        print(f"   ❄️ Frozen: {name}")

optimizer = optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=0.01)
criterion = nn.CrossEntropyLoss()

# 스케줄러 설정 (main.py와 동일)
t_total = 5000  # num_steps
warmup_steps = 500
scheduler = WarmupCosineSchedule(optimizer, warmup_steps=warmup_steps, t_total=t_total)

# ===================== 학습 루프 =====================
print(f"\n🎯 학습 시작...")
print(f"   Source: {len(source_loader)} batches, {len(filtered_source_paths)} images")
print(f"   Target Train: {len(target_loader)} batches, {len(filtered_target_train_paths)} images")
print(f"   Target Test: {len(filtered_target_test_paths)} images")
print(f"   Classes: {num_classes}")

# 체크포인트 관리 (main.py와 동일)
best_acc = 0.0
if not os.path.exists('./output/leader_filename_47class'):
    os.makedirs('./output/leader_filename_47class')

for file in os.listdir('./output/leader_filename_47class'):
    if 'cls_lora_cosine' in file and 'checkpoint' in file:
        try:
            acc = float(file.split('_')[4])
            if acc > best_acc:
                best_acc = acc
        except:
            continue

print(f"   🏆 Best accuracy so far: {best_acc:.4f}")

# Step 기반 학습 (main.py와 동일)
t_total = 5000  # num_steps
len_source = len(source_loader)
len_target = len(target_loader)

for global_step in range(1, t_total + 1):
    model.train()
    
    # Iterator 관리 (main.py와 동일)
    if (global_step-1) % (len_source-1) == 0:
        iter_source = iter(source_loader)    
    if (global_step-1) % (len_target-1) == 0:
        iter_target = iter(target_loader)
    
    try:
        data_source = next(iter_source)
        data_target = next(iter_target)
    except StopIteration:
        iter_source = iter(source_loader)
        iter_target = iter(target_loader)
        data_source = next(iter_source)
        data_target = next(iter_target)
    
    x_s, y_s = data_source[0].to(DEVICE), data_source[1].to(DEVICE)
    x_t, y_t, _ = data_target[0].to(DEVICE), data_target[1].to(DEVICE), data_target[2]
    
    optimizer.zero_grad()
    
    # Forward pass (main.py와 동일한 9개 반환값)
    logits_s, logits_t, loss_ad_local, loss_rec, x_s_feat, x_t_feat, temp_mask, proj_s, proj_t = model(
        x_s=x_s, x_t=x_t, ad_net=None, cp_mask=None, optimal_flag=1)
    
    # Classification loss
    loss_clc_s = criterion(logits_s, y_s)
    loss_clc_t = criterion(logits_t, y_t)
    
    # Contrastive loss
    loss_contrastive = contrastive_loss(proj_s, proj_t, temperature=0.1)
    
    # Combined loss (main.py와 동일)
    loss = loss_clc_s + loss_clc_t + 0.1 * loss_contrastive
    
    loss.backward()
    
    # 그래디언트 클리핑 (main.py와 동일)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    
    optimizer.step()
    scheduler.step()
    
    # 로깅 (main.py와 동일)
    if global_step % 100 == 0:
        print(f"[Step {global_step}/{t_total}] "
              f"Loss: {loss.item():.4f}, "
              f"Source Loss: {loss_clc_s.item():.4f}, "
              f"Target Loss: {loss_clc_t.item():.4f}, "
              f"Contrastive Loss: {loss_contrastive.item():.4f}")
    
    # 검증 (main.py와 동일한 주기)
    if global_step % 100 == 0:
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(test_loader):
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                logits, _, _, _ = model(x_s=images)
                loss = criterion(logits, labels)
                
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(logits, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss /= val_total
        val_acc = val_correct / val_total
        
        print(f'Step [{global_step}/{t_total}] '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
        
        # 모델 저장 (main.py와 동일한 방식)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f'./output/leader_filename_47class/cls_lora_cosine{best_acc:.4f}_checkpoint.pth')
            print(f"   🎉 New best accuracy: {best_acc:.4f}")
            
            # 이전 체크포인트 삭제
            for file in os.listdir('./output/leader_filename_47class'):
                if 'cls_lora_cosine' in file and 'checkpoint' in file:
                    try:
                        if best_acc > float(file.split('_')[4]):
                            os.remove('./output/leader_filename_47class/' + file)
                    except:
                        continue

print(f"\n🏆 최종 Best Accuracy: {best_acc:.4f}")
print("🎯 학습 완료!") 