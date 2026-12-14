This project runs the code from this commit:

https://github.com/vidalt/DRAFT/tree/22e832e3726a9f18bbbeaed108a220ef4db237fb

The paper that the project is referring to: https://proceedings.mlr.press/v235/ferry24a.html 

Installation setup (Linux, Macbook, WSL):

#Required installed library: git

#Commands to run:

## Installation Setup (Linux, macOS, WSL)

### 1. Clone the project

```bash
git clone https://github.com/vvennela/CMPE-257-Project.git
cd CMPE-257-Project
```

### 2. Install uv (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart your terminal or reload your shell configuration.

### 3. Download the DRAFT dependency

```bash
mkdir -p .vendor

git clone --filter=blob:none --no-checkout \
  https://github.com/vidalt/DRAFT.git .vendor/DRAFT

git -C .vendor/DRAFT sparse-checkout set --no-cone \
  '/DRAFT.py' '/utils.py' '/datasets_infos.py' \
  '/data/' '/LICENSE' '/README.md'

git -C .vendor/DRAFT checkout --detach \
  22e832e3726a9f18bbbeaed108a220ef4db237fb
```

### 4. Create Python virtual environment

```bash
uv venv --python 3.13.9 .venv

source .venv/bin/activate
```

### 5. Install dependencies

```bash
uv pip install numpy==2.5.5 scipy==1.18.1 pandas==2.3.2 \
  scikit-learn==1.9.1 ortools==9.15.6755 matplotlib==3.10.6
```

### 6. Run experiments

```bash
bash run_study.sh
```
