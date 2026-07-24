# Spatio-Temporal GNN for Cross-Asset Lead-Lag Modeling

A clean, modular reference implementation of a **Spatio-Temporal Graph Neural
Network** (GAT + GRU) that forecasts the cross-section of forward asset returns
by exploiting **lead-lag** relationships between assets.

The project runs **out-of-the-box on synthetic data** — no API keys, no large
downloads — while keeping the data layer swappable for real CSV/Parquet feeds.

---

## Financial Intuition — Lead-Lag Effects

Markets do not move in lockstep. Information is absorbed by some assets before
others: a large, liquid "leader" (e.g. a sector bellwether or an index future)
often reacts first, and correlated "followers" catch up with a short lag.
Classical factor models treat assets independently and miss this **relational,
time-delayed structure**.

We model the universe as a **dynamic graph**:

* **Nodes** = assets, with features (recent returns, volatility).
* **Edges** = statistical linkages, rebuilt each day from a **rolling
  correlation** matrix and pruned to the strongest connections.

A **Graph Attention Network (GAT)** lets each asset attend to its most relevant
neighbors (spatial mixing), and a **GRU** models how those neighborhood
embeddings evolve over the lookback window (temporal dynamics). The head then
predicts each asset's forward return — a signal we score with the
**Information Coefficient (IC)** and **Rank IC**, the standard cross-sectional
quant metrics.

The synthetic generator deliberately injects a one-day spillover from each
sector's leader to its followers, so a correctly wired model should recover a
**positive out-of-sample Rank IC**.

---

## Data Flow

```mermaid
flowchart LR
    A[Synthetic Generator<br/>polars prices] --> B[Rolling Correlation<br/>Graph Builder]
    B --> C[PyG Dataset<br/>x, edge_index, edge_attr, y]
    C --> D[ST-GNN<br/>GAT spatial + GRU temporal]
    D --> E[Walk-Forward<br/>Validation]
    E --> F[Rank IC / Pearson IC]
```

---

## Architecture

```text
gnn_cross_asset/
├── README.md
├── requirements.txt
├── main.py                   # CLI entry point (click)
└── src/
    ├── config.py             # Centralized hyperparameters & paths (dataclass)
    ├── data/
    │   ├── generator.py      # Synthetic block-covariance + lead-lag prices (polars)
    │   └── dataset.py        # PyG Dataset yielding daily graph samples
    ├── graph/
    │   └── builder.py        # Rolling correlation -> sparse edge_index/edge_attr
    ├── models/
    │   └── st_gnn.py         # GAT (spatial) + GRU (temporal) + MLP head
    └── training/
        ├── engine.py         # Expanding-window walk-forward CV
        └── metrics.py        # Information Coefficient (IC) & Rank IC
```

**Design principles:** strict separation of concerns, full type hints, concise
docstrings, every file under ~150 lines, and a single source of truth for
configuration (`src/config.py`).

---

## Installation

Requires Python 3.10+.

```bash
cd gnn_cross_asset
python -m venv .venv && source .venv/bin/activate

# Install PyTorch first (pick the build matching your platform/CUDA):
#   https://pytorch.org/get-started/locally/
pip install torch

# PyTorch Geometric (see its install guide if wheels are unavailable):
#   https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
pip install torch-geometric

# Remaining dependencies
pip install -r requirements.txt
```

> **Note:** `torch` and `torch-geometric` ship platform-specific wheels, so they
> are best installed via the official guides above. `requirements.txt` pins the
> minimum versions used here.

---

## Running

```bash
python main.py
```

The defaults are sized to run end-to-end in a few minutes on a CPU (~3 min on
an 8-core machine). Example output:

```text
1/3  Generating synthetic cross-asset prices...
     prices: 750 days x 50 assets
2/3  Building dynamic graphs + dataset...
     dataset: 725 daily graph samples
3/3  Walk-forward training + validation...

  fold | train | val  | Rank IC | Pearson IC
  -----+-------+------+---------+-----------
    1  |   181 |  181 |  +0.0091 |  +0.0181
    2  |   362 |  181 |  +0.0785 |  +0.0876
    3  |   543 |  182 |  +0.0527 |  +0.0618

  Mean out-of-sample Rank IC:    +0.0468
  Mean out-of-sample Pearson IC: +0.0558
```

Out-of-sample Rank IC is positive and tends to strengthen as the expanding
training window grows — the model progressively recovers the injected lead-lag
signal. (A daily Rank IC of ~0.03–0.05 is considered strong in real markets.)

Scale up for a longer, stronger (but slower) run via flags:

```bash
python main.py --num-assets 50 --num-days 1500 --epochs 20 --n-splits 5
```

---

## Swapping in Real Data

Replace `generate_prices` with any loader that returns a `polars.DataFrame`
containing an integer `day` column plus one float price column per asset named
`asset_000`, `asset_001`, …. Everything downstream (graph construction, dataset,
model, validation) is agnostic to the data source.

```python
import polars as pl
prices = pl.read_parquet("prices.parquet")  # columns: day, asset_000, ...
dataset = CrossAssetDataset(prices, CONFIG)
```

---

## Metrics

* **Pearson IC** — correlation between predicted and realized cross-sectional
  returns on each day, averaged over the out-of-sample period.
* **Rank IC (Spearman)** — the rank-based, outlier-robust variant and the
  headline metric reported here.

cd "gnn_cross_asset"
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric && pip install -r requirements.txt
python main.py