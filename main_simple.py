# coding=utf-8
"""
🎯 CLS Token Fine-tuning: Domain Adaptation (Simple Version)
- 목적: DINOv2 백본 기반 이미지 분류 실험
- 설정: 하드코딩된 파라미터 (parser argument 없음)
- 실행: python main_simple.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import math
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from modules.scheduler import WarmupCosineSchedule
import os
import glob
import random
import numpy as np
from PIL import Image
import timm
from tqdm import tqdm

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

# ===================== 손실 함수 =====================
def contrastive_loss(proj_s, proj_t, temperature=0.1):
    """Contrastive loss for domain adaptation"""
    proj_s = torch.nn.functional.normalize(proj_s, dim=1)
    proj_t = torch.nn.functional.normalize(proj_t, dim=1)
    sim_matrix = torch.mm(proj_s, proj_t.t()) / temperature
    labels = torch.arange(proj_s.size(0)).to(proj_s.device)
    loss = torch.nn.functional.cross_entropy(sim_matrix, labels)
    return loss

class CosineClassifier(nn.Module):
    """Cosine Classification"""
    def __init__(self, dim=384, num_classes=47, temperature=0.1):
        super(CosineClassifier, self).__init__()
        self.temperature = temperature
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        
    def forward(self, x):
        x_norm = torch.nn.functional.normalize(x, dim=1)
        weight_norm = torch.nn.functional.normalize(self.weight, dim=1)
        logits = torch.mm(x_norm, weight_norm.t()) / self.temperature
        return logits

class LoRALayer(nn.Module):
    """LoRA (Low-Rank Adaptation)"""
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
    """CLS Token Adapter"""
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

class DINOSmallCLSFinetune(nn.Module):
    """DINO-Small with CLS Token Fine-tuning"""
    def __init__(self, num_classes=47, img_size=256, freeze_backbone=True, use_lora=False, use_cosine=False):
        super(DINOSmallCLSFinetune, self).__init__()
        
        print("🎯 Initializing DINO-Small with CLS Token Fine-tuning...")
        
        # DINO-Small 모델 로드
        self.dino_model = timm.create_model('vit_small_patch14_dinov2', 
                                           pretrained=True, 
                                           num_classes=0,
                                           img_size=img_size)
        
        # Backbone freeze
        if freeze_backbone:
            for param in self.dino_model.parameters():
                param.requires_grad = False
            print("   ✅ Backbone frozen")
        else:
            print("   🔄 Backbone trainable")
        
        # LoRA 적용
        self.use_lora = use_lora
        if use_lora:
            self.cls_lora = LoRALayer(384, 384)
            print("   🔧 LoRA applied to CLS token processing")
        
        # CLS Adapter 추가
        self.cls_adapter = CLSAdapter(dim=384, hidden_dim=128)
        
        # Domain-specific 분류기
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
    
    def get_cls_token(self, x):
        """DINO에서 CLS token 추출"""
        x = self.dino_model.patch_embed(x)
        x = self.dino_model._pos_embed(x)
        
        cls_token = self.dino_model.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        
        for block in self.dino_model.blocks:
            x = block(x)
        
        cls_token = x[:, 0]  # [B, 384]
        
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
            
            # Dummy values for compatibility with main.py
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

# ===================== 데이터 처리 함수 =====================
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
            image = Image.new('RGB', (IMG_SIZE, IMG_SIZE), color='gray')
            
        if self.transform:
            image = self.transform(image)
            
        if self.mode == 'target':
            return image, label, idx
        else:
            return image, label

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
                                    transform=transform_source, mode='source')
target_train_dataset = FilenameBasedDataset(filtered_target_train_paths, filtered_target_train_labels, 
                                          transform=transform_target, mode='target')
target_test_dataset = FilenameBasedDataset(filtered_target_test_paths, filtered_target_test_labels, 
                                         transform=transform_test, mode='source')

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



t_total = 5000  # num_steps
warmup_steps = 500
scheduler = WarmupCosineSchedule(optimizer, warmup_steps=warmup_steps, t_total=t_total)

# ===================== 학습 루프 =====================
print(f"\n🎯 학습 시작...")
print(f"   Source: {len(source_loader)} batches, {len(filtered_source_paths)} images")
print(f"   Target Train: {len(target_loader)} batches, {len(filtered_target_train_paths)} images")
print(f"   Target Test: {len(target_test_paths)} images")
print(f"   Classes: {num_classes}")

# 체크포인트 관리 (main.py와 동일)
best_acc = 0.0
if not os.path.exists('./output/leader_filename_47class'):
    os.makedirs('./output/leader_filename_47class')

for file in os.listdir('./output/leader_filename_47class'):
    if 'simple_' in file and 'checkpoint' in file:
        try:
            acc = float(file.split('_')[1])
            if acc > best_acc:
                best_acc = acc
        except:
            continue

print(f"   🏆 Best accuracy so far: {best_acc:.4f}")

# Step 기반 학습 (main.py와 동일)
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
            torch.save(model.state_dict(), f'./output/leader_filename_47class/simple_{best_acc:.4f}_checkpoint.pth')
            print(f"   🎉 New best accuracy: {best_acc:.4f}")
            
            # 이전 체크포인트 삭제
            for file in os.listdir('./output/leader_filename_47class'):
                if 'simple_' in file and 'checkpoint' in file:
                    try:
                        if best_acc > float(file.split('_')[1]):
                            os.remove('./output/leader_filename_47class/' + file)
                    except:
                        continue

print(f"\n🏆 최종 Best Accuracy: {best_acc:.4f}")
print("🎯 학습 완료!")
