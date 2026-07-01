# Machine Learning 2025

PyTorch 기초부터 Transformer 구현까지 학습한 Jupyter Notebook과 Python 구현 코드를 정리한 저장소입니다. 노트북은 학습 흐름을 따라 실행할 수 있고, 실제 구현 코드는 단원별로 `code/` 아래에 분리했습니다.

## Repository Structure

```text
.
├── code/
│   ├── 01_pytorch_basic/      # PyTorch tensor, classifier, neural network 구현 코드
│   └── 02_transformer/        # Transformer layer/model/utility 구현 코드
├── notebooks/
│   ├── 01_pytorch_basic/      # PyTorch 기본 및 신경망 실습 노트북
│   └── 02_transformer/        # Transformer 구현 실습 노트북
├── data/                      # 로컬 데이터셋 저장 위치, Git에는 포함하지 않음
├── media/                     # 문서/README용 이미지나 결과물 저장 위치
├── requirements.txt
└── README.md
```

## Contents

### 01. PyTorch Basic

| Notebook | Main Topics | Code |
| --- | --- | --- |
| `A1_pytorch101.ipynb` | Tensor 생성, indexing, reshaping, broadcasting, GPU 사용 | `pytorch101.py` |
| `A2_linear_classifier.ipynb` | CIFAR-10 전처리, Softmax loss, vectorization, linear classifier 학습 | `linear_classifier.py`, `utils.py` |
| `A3_two_layer_net.ipynb` | Two-layer neural network, forward/backward pass, toy data와 CIFAR-10 학습 | `two_layer_net.py` |
| `A4_fully_connected_networks.ipynb` | Linear/ReLU layer, deep fully-connected network, SGD/Momentum/RMSProp/Adam | `fully_connected_networks.py` |
| `A5_my_networks.ipynb` | 직접 설계한 PyTorch network와 training/evaluation loop | `my_networks.py` |

### 02. Transformer

| Notebook | Main Topics | Code |
| --- | --- | --- |
| `Transformer.ipynb` | Multi-head attention, positional encoding, Transformer decoder/encoder block, image captioning workflow | `layers.py`, `transformer.py`, `utils.py` |

## Quick Start

```powershell
git clone git@github.com:jaeho-park-0318/machine-learning-2025.git
cd machine-learning-2025

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

jupyter lab
```

노트북에는 각 단원의 `code/` 경로를 자동으로 추가하는 setup cell이 들어 있습니다. 따라서 `notebooks/...` 아래의 노트북을 열어도 기존 import 방식으로 실행할 수 있습니다.

## Data and Artifacts

- `data/`는 CIFAR-10, COCO 등 로컬 데이터셋을 내려받거나 압축 해제하는 위치입니다.
- 대용량 데이터, 모델 checkpoint, NumPy/HDF5 dump 파일은 Git에 올리지 않도록 `.gitignore`에 제외했습니다.
- README나 보고서에 필요한 작은 이미지 파일은 `media/`에 추가할 수 있습니다.

## Suggested Study Order

1. `notebooks/01_pytorch_basic/A1_pytorch101.ipynb`
2. `notebooks/01_pytorch_basic/A2_linear_classifier.ipynb`
3. `notebooks/01_pytorch_basic/A3_two_layer_net.ipynb`
4. `notebooks/01_pytorch_basic/A4_fully_connected_networks.ipynb`
5. `notebooks/01_pytorch_basic/A5_my_networks.ipynb`
6. `notebooks/02_transformer/Transformer.ipynb`

