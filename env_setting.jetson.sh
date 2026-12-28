#!/bin/bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# 코드 다운로드
git clone https://github.com/jeheon1905/gnn-molecular-ml-tutorial.git
cd gnn-molecular-ml-tutorial
git submodule update --init --recursive  # install MolCLR

# conda 환경 생성
conda create -y -n gnn-tutorial python=3.10

# 환경 활성화
conda activate gnn-tutorial

# PyTorch & PyG 설치
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
pip install "numpy<2.0"
# 2026년 캠프에서 Jetson 동작을 확인한 시점의 PyG 버전으로 고정한다.
# 고정하지 않으면 2.8.x 가 설치되는데, torch 2.2.2 와의 조합은 검증된 적이 없다.
# (Colab 용 practice-colab 브랜치에서는 반대로 고정하지 않는다 — torch 가 최신이라
#  옛 PyG 를 고정하면 오히려 import 가 깨진다)
pip install torch_geometric==2.7.0

# Dependencies 설치
# numpy 를 여기서도 고정해야 한다. 위의 pip install "numpy<2.0" 만으로는
# 이 conda install 이 numpy 2.x 로 덮어써 버린다 (conda 는 pip 가 설치한 numpy 를
# 자기 의존성으로 인정하지 않는다). torch 2.2.2 는 numpy 1.x ABI 로 빌드되어
# numpy 2.x 와 조합하면 tensor.numpy() 결과의 속성 접근부터 깨진다.
conda install -y -c conda-forge rdkit=2024.09.6 seaborn "numpy<2"
pip install scikit-learn==1.4.2 pandas matplotlib

# Jupyter kernel 등록
pip install jupyterlab ipykernel
python -m ipykernel install --user --name gnn-tutorial --display-name "Python (gnn-tutorial)"

# Jupyter lab 실행
# jupyter lab notebooks/rdkit_molecular_graph_tutorial.ipynb

