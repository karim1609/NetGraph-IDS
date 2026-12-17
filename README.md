# NetGraph-IDS

**NetGraph-IDS** is a self-supervised Graph Neural Network + Transformer Autoencoder intrusion detection system for NetFlow traffic, featuring an interactive **Streamlit** dashboard for threshold tuning, error analysis, and local IP graph inspection.

<p align="center">
  <img src="figures/full_pipeline.png" alt="NetGraph-IDS pipeline architecture">
</p>

---

## Key Features

- **Inductive Graph Flow Embeddings (`SAGELayer`)**: Encodes each NetFlow record with its local topological IP communication neighborhood using PyTorch Geometric.
- **Temporal Sequence Reconstruction (`TransformerAutoencoder`)**: Learns normal traffic co-occurrence patterns across sliding flow windows (`SequentialDataset`) and flags high-reconstruction-error flows as potential intrusions.
- **Interactive Visualization Dashboard (`app.py`)**:
  - Live anomaly threshold slider with instant **Macro F1**, **PR-AUC**, **Precision**, **Recall**, and **Confusion Matrix** updates.
  - Benign vs. Attack reconstruction error distribution and Precision-Recall curve.
  - Flagged flows explorer (`All Flagged`, `True Positives`, `False Positives`, `False Negatives`) with **1-hop IP neighborhood** graph visualization.
- **Split Protocols**: Supports `stratified`, `temporal`, and `temporal_shift_aware` (`pre_shift` / `post_shift`) evaluation splits.
- **Cross-Platform**: Includes Windows-safe `DataLoader` worker handling (`num_workers=0` on Windows) alongside multi-worker loading on Linux.

---

## Project Structure

```text
.
├── app.py                  # Interactive Streamlit visualization dashboard
├── main.py                 # CLI entry point for training and evaluation
├── pyproject.toml          # Dependencies, Ruff, and Pytest configuration
├── configs/                # Dataset YAML configurations
│   ├── NF-UNSW-NB15-v2.yaml
│   ├── NF-UNSW-NB15-v3.yaml
│   ├── NF-CSE-CIC-IDS2018-v2.yaml
│   └── NF-CSE-CIC-IDS2018-v3.yaml
├── models/
│   └── graphids.py         # SAGELayer, TransformerAutoencoder, GraphIDS
├── utils/
│   ├── dataloaders.py      # NetFlowDataset, SequentialDataset, collate_fn
│   ├── parser.py           # CLI and YAML config parser
│   ├── shift_segments.py   # Temporal shift-aware day split helpers
│   └── trainers.py         # Training, validation, thresholding, and testing
└── tests/                  # Synthetic-data pytest suite
```

---

## Installation

This project uses Python `>=3.11` (tested on Python `3.12`) and [uv](https://docs.astral.sh/uv/) for dependency management, configured for **PyTorch 2.8.0 + CUDA 12.8** and **PyTorch Geometric 2.7.0**.

### Using `uv`

```bash
uv sync
```

### Using `pip` (Windows / local `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install torch-geometric==2.7.0 pyg_lib -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
.\.venv\Scripts\python.exe -m pip install scikit-learn scipy pandas pytest wandb pyyaml streamlit plotly
```

*Note: To target a different CUDA version, update the `[tool.uv.index]` URL in `pyproject.toml`.*

---

## Datasets

NetGraph-IDS expects NetFlow CSV files under `data/<dataset_name>/<dataset_name>.csv` for one of:
- `NF-UNSW-NB15-v2`
- `NF-UNSW-NB15-v3`
- `NF-CSE-CIC-IDS2018-v2`
- `NF-CSE-CIC-IDS2018-v3`

You can download them from the [UQ NIDS Datasets](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) page or via `kagglehub` (for example, `ndayisabae/nf-unsw-nb15-v3`):

```python
import kagglehub

path = kagglehub.dataset_download("ndayisabae/nf-unsw-nb15-v3")
print("Path to dataset files:", path)
```

Place the CSV at `data/NF-UNSW-NB15-v3/NF-UNSW-NB15-v3.csv`. Processed PyG graphs and the fitted `MinMaxScaler` are cached automatically under `data/pyg_graph_data/<dataset_name>/`.

---

## Usage

### 1. Train & Evaluate

```bash
uv run main.py --data_dir data/ --config configs/NF-UNSW-NB15-v3.yaml
```

For **4 GB VRAM GPUs** (e.g., RTX 3050 Laptop), you can run a lighter pass with `--fraction`, `--batch_size`, and `--fanout`:

```powershell
.\.venv\Scripts\python.exe main.py --data_dir data/ --config configs/NF-UNSW-NB15-v3.yaml --fraction 0.1 --batch_size 2048 --fanout 4096
```

Weights & Biases runs in **offline mode** by default (no login required). Pass `--wandb` to enable online syncing.

### 2. Evaluate a Saved Checkpoint

```bash
uv run main.py --data_dir data/ --config configs/NF-UNSW-NB15-v3.yaml --checkpoint checkpoints/GraphIDS_NF-UNSW-NB15-v3_24.ckpt --seed 24 --test
```

### 3. Launch the Visualization Dashboard

```bash
uv run streamlit run app.py
```

Or on Windows with `.venv`:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Development & Testing

Install development tools (`ruff`, `ty`, `pre-commit`):

```bash
uv sync --extra dev
```

Run linting, type checking, and the synthetic-data test suite:

```bash
uv run ruff check .
uv run ty check .
uv run pytest
```

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](./LICENSE).

Based on the NeurIPS 2025 paper *"Self-Supervised Learning of Graph Representations for Network Intrusion Detection"* (Guerra et al., 2025). See [CITATION.cff](./CITATION.cff) for citation details.
