# CIFAR-10 Classification — Week 3

Small starter project for CST.620.100 Computer Vision (Week 3).

**Overview**
- **Purpose:** Train a small CNN on CIFAR-10 (subset) and evaluate accuracy.
- **Code location:** `src/` contains `main.py`, `model.py`, and `preprocess.py`.
- **Data:** The repository expects CIFAR-10 data in `data/` (the code will also download it if missing).

**Repository Structure**
- `data/` : CIFAR-10 batches (can be pre-downloaded or created by `torchvision.datasets`).
- `src/` : Python source files.
  - `main.py` : Entry point that runs training.
  - `preprocess.py` : Loads and filters CIFAR-10, builds DataLoaders.
  - `model.py` : Defines a small CNN and training/evaluation loops.

**Requirements**
- See `requirements.txt` for packages to install.

**Setup (Windows PowerShell)**
1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Upgrade pip and install requirements:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Run**
- From the repository root, run:

```powershell
python .\src\main.py
```

This will prepare the CIFAR-10 data (download if needed), create reduced DataLoaders, train the CNN for a few epochs, and print progress and final evaluation accuracy.

**Notes & Tips**
- `requirements.txt` lists `torch` and `torchvision`. If you have a CUDA-capable GPU and want GPU-enabled PyTorch, install the appropriate `torch` wheel for your CUDA version as described on https://pytorch.org/get-started/locally/.
- If CIFAR-10 is already present in `data/cifar-10-batches-py/`, the code will use those files; otherwise `torchvision` will download the dataset.
- If you encounter memory issues, reduce the `batch_size` in `preprocess.py`.

**Author / Course**
- Instructor / repo: `leew2` — CST.620.100 ComputerVision Week 3 starter code.
