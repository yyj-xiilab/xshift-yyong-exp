# 🎯 CLS Token Fine-tuning: Domain Adaptation

DINOv2 백본을 기반으로 한 CLS Token Fine-tuning을 통한 도메인 적응 실험 코드입니다.

## 📋 프로젝트 개요

### 목적
- **Domain Adaptation**: 합성 데이터(SDXL)에서 실제 데이터로의 도메인 적응
- **CLS Token Fine-tuning**: DINOv2의 CLS token을 도메인별로 최적화
- **Parameter Efficient**: LoRA와 Adapter를 통한 효율적인 fine-tuning

### 주요 특징
- 🎯 **CLS Token 중심 학습**: DINOv2의 CLS token을 도메인별로 적응
- 🔧 **LoRA 지원**: 파라미터 효율적인 fine-tuning
- 📐 **Cosine Classifier**: 더 나은 generalization을 위한 cosine similarity 기반 분류
- 🔄 **Contrastive Learning**: 도메인 간 유사성 학습
- 📦 **모듈화된 구조**: 재사용 가능한 컴포넌트들

## 🏗️ 프로젝트 구조

```
xshift-yong/
├── modules/                    # 모듈화된 컴포넌트들
│   ├── __init__.py            # 패키지 초기화
│   ├── losses.py              # 손실 함수들
│   ├── components.py          # 모델 컴포넌트들
│   ├── models.py              # 메인 모델 정의
│   ├── datasets.py            # 데이터셋 클래스들
│   └── utils.py               # 유틸리티 함수들
├── main_simple.py             # 단일 파일 버전
├── main_modular.py            # 모듈화된 버전 (추천)
└── README.md                  # 이 파일
```

## 🚀 실행 방법

### 1. 모듈화된 버전 (추천)
```bash
python main_modular.py
```

### 2. 단일 파일 버전
```bash
python main_simple.py
```

## 📊 데이터셋

### 데이터 경로 설정
```python
# 하드코딩된 설정 (main_modular.py 상단에서 수정 가능)
SOURCE_DIR = "/DATA_17/VM_team/Dataset/LVM_Datasets/LVM_ori/SDXL_meta_v1/images"  # 합성 데이터
TARGET_TRAIN_DIR = "/DATA/yyj/WACV2025-FFTAT/data/fixed_augmented_100"            # 실제 데이터 (훈련)
TARGET_TEST_DIR = "/DATA/yyj/WACV2025-FFTAT/data/fixed_test_rest"                 # 실제 데이터 (테스트)
```

### 데이터 형식
- **Source**: PNG 파일, 파일명에서 라벨 추출 (예: `a_train_05531_meta_v1.png` → `train`)
- **Target**: 폴더명이 라벨 (예: `/path/to/Pickup truck/image.png` → `Pickup truck`)

## 🧠 모델 구조

### DINOSmallCLSFinetune
```
DINOv2 Backbone (frozen)
    ↓
CLS Token Extraction
    ↓
LoRA (optional)
    ↓
CLS Adapter
    ↓
Cosine/Linear Classifier
```

### 주요 컴포넌트

#### 1. CLSAdapter
- CLS token을 domain-specific representation으로 변환
- Residual connection과 LayerNorm 포함

#### 2. CosineClassifier
- Cosine similarity 기반 분류기
- 더 나은 generalization 성능

#### 3. LoRALayer
- 파라미터 효율적인 fine-tuning
- Low-rank decomposition 사용

## ⚙️ 설정

### 하이퍼파라미터
```python
BATCH_SIZE = 4
NUM_EPOCHS = 100
LEARNING_RATE = 3e-2
IMG_SIZE = 256
```

### 모델 설정
```python
USE_LORA = True          # LoRA 사용 여부
USE_COSINE = True        # Cosine Classifier 사용 여부
FREEZE_BACKBONE = True   # Backbone freeze 여부
```

## 📈 학습 과정

### 1. 데이터 로딩
- Source 데이터 (합성): SDXL_meta_v1
- Target Train 데이터 (실제): fixed_augmented_100
- Target Test 데이터 (실제): fixed_test_rest

### 2. 라벨 매핑
- 전체 라벨을 오름차순 정렬 후 인덱스 부여
- 유효하지 않은 라벨 필터링

### 3. 학습 루프
- Source와 Target 데이터를 번갈아가며 학습
- Classification Loss + Contrastive Loss
- 매 epoch마다 검증 수행

### 4. 모델 저장
- Best accuracy 달성 시 자동 저장
- 파일명: `best_model_acc_{accuracy}.pth`

## 🔧 모듈 설명

### modules/losses.py
```python
def contrastive_loss(proj_s, proj_t, temperature=0.1):
    """도메인 적응을 위한 contrastive loss"""
```

### modules/components.py
```python
class CosineClassifier(nn.Module):    # Cosine similarity 분류기
class LoRALayer(nn.Module):          # 파라미터 효율적 fine-tuning
class CLSAdapter(nn.Module):         # CLS token adapter
```

### modules/models.py
```python
class DINOSmallCLSFinetune(nn.Module):
    """DINO-Small with CLS Token Fine-tuning"""
```

### modules/datasets.py
```python
class FilenameBasedDataset(Dataset):
    """파일명 기반 데이터셋"""
```

### modules/utils.py
```python
class AverageMeter:           # 평균값 계산
def simple_accuracy():        # 정확도 계산
def count_parameters():       # 파라미터 수 계산
```

## 📊 결과

### 출력 예시
```
🎯 CLS Token Fine-tuning 시작...
   Device: cuda
   Batch Size: 4
   Learning Rate: 0.03
   LoRA: True
   Cosine Classifier: True

📊 데이터 로딩 중...
   SDXL_meta_v1 (source): 1000 images
   fixed_augmented_100 (target train): 500 images
   fixed_test_rest (target test): 200 images

[라벨명 ↔ 인덱스 매핑]
라벨명: car              → 인덱스: 0
라벨명: train            → 인덱스: 1
...

🎯 학습 시작...
   Source: 250 batches, 1000 images
   Target Train: 125 batches, 500 images
   Target Test: 200 images
   Classes: 47

Epoch [1/100] Train Loss: 2.3456, Train Acc: 0.2345 Val Loss: 2.1234, Val Acc: 0.2567
   🎉 New best accuracy: 0.2567
```

## 🛠️ 의존성

### 필수 패키지
```bash
pip install torch torchvision
pip install timm
pip install tqdm
pip install pillow
pip install numpy
```

### 권장 환경
- Python 3.8+
- PyTorch 1.12+
- CUDA 지원 GPU (권장)

## 🔄 확장 가능성

### 새로운 Loss 추가
```python
# modules/losses.py에 추가
def new_loss_function():
    """새로운 손실 함수"""
    pass
```

### 새로운 Component 추가
```python
# modules/components.py에 추가
class NewComponent(nn.Module):
    """새로운 컴포넌트"""
    pass
```

### 새로운 Dataset 추가
```python
# modules/datasets.py에 추가
class NewDataset(Dataset):
    """새로운 데이터셋"""
    pass
```

## 📝 라이센스

이 프로젝트는 연구 목적으로 제작되었습니다.

## 🤝 기여

버그 리포트나 기능 제안은 언제든 환영합니다!

---

**🎯 CLS Token Fine-tuning으로 도메인 적응을 성공적으로 수행하세요!** 