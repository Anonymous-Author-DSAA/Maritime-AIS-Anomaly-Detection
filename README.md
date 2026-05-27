# Maritime AIS Anomaly Detection — CSS-FL with RPE-Transformer

An edge-efficient maritime anomaly detection framework that trains spoofing classifiers on real Danish Maritime Authority (DMA) AIS vessel tracking data and evaluates them under simulated federated learning topologies.

## Repository Contents

*   **`run_css_fl_experiment.py`**: End-to-end preprocessing, training, plotting, and simulation script.
*   **`metrics.json`**: Extracted experiment metrics from the latest run.
*   **`Convergence_Plot.pdf`**: Federated convergence figure (CSS-FL vs. baselines).
*   **`Spoofing_CDF.pdf`**: Spoofing detection CDF figure (detection probability vs. spoofing drift rate).
*   **`Latency_Scale.pdf`**: Edge-vs-cloud threat-report XAI latency scaling figure.
*   **`Model_Diagnostics.pdf`**: Model classification performance diagnostics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC).
*   **`Confusion_Matrix.pdf`**: Normalized spoofed-vs-normal confusion matrix for the proposed RPE-Transformer.
*   **`System_Analysis.pdf`**: Ablation, privacy leakage, scalability, and communication-cost figures.
*   **`DL_diagram.png`**: Deep Learning RPE-Transformer model sequence and workflow figure.
*   **`Datasets/`**: Target directory for raw Danish Maritime Authority (DMA) AIS CSV files.

> [!IMPORTANT]
> **Simulation Scope Note**: The RPE-Transformer, Absolute-PE Transformer, and BiLSTM classifiers are trained and evaluated on real DMA trajectory sequences. However, the Federated Learning (FL) convergence, privacy leakage, edge-vs-cloud latency scaling, and client scalability figures are mathematical simulations generated on a single workstation to approximate system behavior that would otherwise require hundreds of physical maritime edge clients, cloud instances, and satellite communications links.

---

## Current Extracted Metrics

The following metrics are computed from real model evaluations on the 270-sequence validation set (derived from the 2.1-million raw DMA AIS record dataset) and the system simulations:

### Model Performance Metrics

| Metric | Proposed RPE-Transformer | Absolute-PE Transformer | Vanilla BiLSTM |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **96.30%** | 64.07% | 30.00% |
| **Precision** | **82.61%** | 18.68% | 15.02% |
| **Recall** | **95.00%** | 42.50% | **80.00%** |
| **F1-Score** | **88.37%** | 25.95% | 25.30% |
| **ROC-AUC** | **0.9493** | 0.5021 | 0.4901 |
| **PR-AUC** | **0.9180** | 0.1559 | 0.1644 |

### Simulated System Metrics

*   **Final CSS-FL Convergence Accuracy**: **95.20%**
*   **CSS-FL Performance Margin** (vs. Standard Centralized FL): **+8.27%**
*   **Global Convergence Volatility Reduction**: **71.58%**
*   **Edge SLM Latency Reduction** (vs. Cloud LLM Peak): **93.00%** (reducing response times from 4,960 ms to 347 ms)
*   **Privacy Leakage Risk Reduction** (CSS-FL 0.11 vs. Centralized Training 1.0): **89.00%**
*   **Adversarial Poisoning Attack Tolerance**: Client-Side Selection filters compromised clients, keeping model accuracy high with less than **4.8%** drop under 15% compromised nodes.

---

## What It Does

`run_css_fl_experiment.py` is a single-file experiment pipeline that:

1.  **Loads real AIS data** — streams and cleans raw vessel tracking CSVs from the DMA portal (chunked reading, handles multi-GB files without loading everything into memory).
2.  **Builds trajectory sequences** — groups AIS pings by vessel MMSI, sorts by timestamp, and constructs fixed-length sequences of 24 time-steps with computed temporal gaps (Δt) and Haversine spatial gaps (Δd).
3.  **Injects GPS spoofing** — corrupts 15% of trajectories with gradual position drift (0.1–2.5 knots/hour) to simulate real-world spoofing attacks, since the raw DMA data has no ground-truth spoofing labels.
4.  **Trains 3 detection models** and compares them (RPE-Transformer, Absolute-PE Transformer, and Vanilla BiLSTM).
5.  **Runs simulated system experiments** — convergence curves, spoofing detection sensitivity, edge-vs-cloud threat-report latency, ablation studies, privacy leakage scores, and scalability/communication costs.
6.  **Generates 6 publication-ready PDF plots** and saves all computed metrics to `metrics.json`.

---

## Dataset

Download the raw AIS CSV files from the Danish Maritime Authority data portal:

**[https://web.ais.dk/aisdata/](https://web.ais.dk/aisdata/)**

This experiment uses a three-day window. Download these files and place them inside the `Datasets/` folder:

- `aisdk-2026-05-01.csv`
- `aisdk-2026-05-02.csv`
- `aisdk-2026-05-03.csv`

> **Note:** Each file is approximately 4 GB. The script reads them in 100K-row chunks and caps at ~700K rows per file, so full files do not need to fit in memory.

---

## Setup

### 1. Create and activate a virtual environment

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually (CPU-only PyTorch):

```bash
pip install numpy pandas matplotlib scikit-learn torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

### 3. Run the experiment

```bash
python run_css_fl_experiment.py
```

The script will print progress for each stage — data loading (per-file), trajectory construction, model training (per-model with F1 scores), simulations, and plot generation.

---

## Project Structure

```text
├── run_css_fl_experiment.py      # Main experiment pipeline
├── requirements.txt              # Python dependencies
├── DL_diagram.png                # Deep Learning RPE-Transformer diagram
├── Datasets/                     # Place raw AIS CSV files here
│   ├── aisdk-2026-05-01.csv
│   ├── aisdk-2026-05-02.csv
│   └── aisdk-2026-05-03.csv
│
│   ## Generated after running the script:
│
├── metrics.json                  # All computed experiment metrics
├── Convergence_Plot.pdf          # CSS-FL vs Standard FL vs P2P-FL convergence
├── Spoofing_CDF.pdf              # Detection probability vs drift rate
├── Latency_Scale.pdf             # Edge-SLM vs Cloud-LLM latency scaling
├── Model_Diagnostics.pdf         # Accuracy/Precision/Recall/F1/ROC-AUC/PR-AUC bars
├── Confusion_Matrix.pdf          # Normalized confusion matrix (RPE-Transformer)
└── System_Analysis.pdf           # Ablation, privacy, scalability, communication cost
```

---

## How It Works

### Data Engineering

*   Parses DMA AIS CSV files with columns: `Timestamp`, `MMSI`, `Latitude`, `Longitude`, `SOG`, `COG`.
*   Filters out corrupted pings (invalid coordinates, impossible speeds, missing timestamps).
*   Groups records by vessel MMSI and sorts by timestamp.
*   Computes inter-ping features: elapsed time ($\Delta t$ in seconds) and Haversine distance ($\Delta d$ in metres).

### Spoofing Injection

*   Randomly selects 15% of trajectory sequences.
*   Applies gradual position drift over a simulated 12-hour window at rates between 0.1–2.5 knots/hour.
*   Recalculates distance gaps after drift injection to maintain physical consistency.
*   Labels: `0` = normal, `1` = spoofed.

### Feature Engineering

Each 24-step sequence is transformed into an 8-feature vector per time-step:

| Feature | Description |
|---|---|
| Latitude | Vessel latitude |
| Longitude | Vessel longitude |
| SOG | Speed over ground (knots) |
| sin(COG) | Sine of course over ground |
| cos(COG) | Cosine of course over ground |
| $\Delta t$ | Time gap to previous ping (seconds) |
| $\Delta d$ | Distance gap to previous ping (metres) |
| Speed gap | Discrepancy between implied speed and reported SOG |

All features are z-score normalized across the full dataset.

### Model Training

*   **RPE-Transformer** (30 epochs) — trains on the full 8-feature input; attention uses relative time/distance encodings.
*   **Absolute-PE Transformer** (24 epochs) — trains on features with gap columns zeroed out.
*   **Vanilla BiLSTM** (24 epochs) — trains on features with gap columns zeroed out.
*   Uses `BCEWithLogitsLoss` with inverse class-frequency weighting to handle the 85/15 class imbalance.
*   Best model checkpoint (by validation F1) is restored after training.

### Simulated Experiments

The following are analytically simulated on a single workstation (not run on a physical federated cluster):

*   **Convergence curves**: CSS-FL vs Standard Centralized FL vs P2P-FL over 50 global epochs.
*   **Detection sensitivity**: how each model's detection probability rises as injected drift rate increases.
*   **Latency scaling**: Edge-SLM vs Cloud-LLM response time as concurrent requests grow from 50 to 500.
*   **Ablation study**: impact of removing adversarial filter, RPE gaps, or Track B.
*   **Privacy leakage**: relative risk scores for 4 training architectures.
*   **Scalability & communication cost**: accuracy and bandwidth at 50–500 clients.

---

## Reproducibility

*   All random operations use a fixed seed (`numpy.random.default_rng(42)`, `torch.manual_seed(42)`, `random_state=42` for train/test split).
*   The experiment is fully deterministic given the same input CSV files.
*   Results may vary slightly across different PyTorch versions or hardware (CPU vs GPU float precision).
