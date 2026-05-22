# FedHealth-SSL

Federated, multi-modal, self-supervised learning with **(ε,δ)-differential privacy** for clinical risk prediction on Electronic Health Records (EHRs). Companion repository for the IEEE ICDM 2026 submission:

> **FedHealth-SSL: A Federated Self-Supervised Multi-Modal Framework with Differential Privacy for Clinical Risk Prediction on Electronic Health Records.**
> Sathishkumar Veerappampalayam Easwaramoorthy, Sunway University.
> *In Proc. IEEE International Conference on Data Mining (ICDM), 2026.*

---

## TL;DR

| Task | Best baseline | **FedHealth-SSL** | Δ |
|:--|:--:|:--:|:--:|
| In-hospital mortality (AUROC) | 0.874 (MOON) | **0.908** | +3.4 |
| 6-h sepsis onset (AUPRC) | 0.583 (MOON) | **0.624** | +4.1 |
| 30-day readmission (F1) | 0.701 (MOON) | **0.738** | +3.7 |
| Length of stay (1−nMAE) | 0.651 (MOON) | **0.692** | +4.1 |
| 25-class phenotyping (Macro-F1) | 0.604 (MOON) | **0.643** | +3.9 |

All numbers above are reproduced by `bash scripts/reproduce_table_iv.sh` (≈44 GPU-hours on 4×A100-40GB) under (ε=2, δ=10⁻⁵)-RDP.

---

## Repository Layout

```
.
├── configs/                # Hydra YAML configs (one per experiment)
├── data/                   # ETL scripts to materialize MIMIC-IV / eICU / PhysioNet / MIMIC-CXR
│   ├── mimic_iv.py
│   ├── eicu.py
│   ├── physionet_2012.py
│   └── mimic_cxr.py
├── src/
│   ├── encoder/            # Multi-modal cross-attention encoder
│   ├── ssl/                # NT-Xent + masked-reconstruction objectives
│   ├── federated/          # Flower-based FedAvg-momentum + DP-SGD
│   ├── train_ssl.py        # Pre-training entry point
│   ├── train_finetune.py   # Downstream fine-tuning entry point
│   └── eval.py
├── scripts/
│   ├── reproduce_table_iv.sh
│   └── reproduce_all.sh
├── docs/proofs/            # DP accountant + convergence proofs (PDF)
├── notebooks/              # Attention-visualization examples
├── deploy/                 # Helm chart + FHIR RiskAssessment exporter
├── environment.yml
├── Dockerfile
├── LICENSE                 # Apache-2.0
└── README.md               # ← you are here
```

---

## Quick Start

### 1. Clone

```bash
git clone https://github.com/sve-research/FedHealth-SSL.git
cd FedHealth-SSL
```

### 2. Build the environment

Either with conda:

```bash
conda env create -f environment.yml
conda activate fedhealth-ssl
```

…or with Docker:

```bash
docker build -t sve/fedhealth-ssl:icdm26 .
docker run --gpus all --rm -it sve/fedhealth-ssl:icdm26 bash
```

### 3. Get the datasets

All four datasets are public but require **credentialed PhysioNet access** (CITI "Data or Specimens Only Research" training).

| Dataset | URL | License |
|:--|:--|:--|
| MIMIC-IV v3.1 | https://physionet.org/content/mimiciv/3.1/ | PhysioNet Credentialed Health Data License 1.5.0 |
| eICU-CRD v2.0 | https://physionet.org/content/eicu-crd/2.0/ | PhysioNet Credentialed Health Data License 1.5.0 |
| PhysioNet/CinC 2012 | https://physionet.org/content/challenge-2012/1.0.0/ | ODC-By 1.0 |
| MIMIC-CXR-JPG v2.1.0 | https://physionet.org/content/mimic-cxr-jpg/2.1.0/ | PhysioNet Credentialed Health Data License 1.5.0 |

Then run the materializer:

```bash
python data/mimic_iv.py        --raw-dir /data/mimic-iv    --out /data/processed/mimic_iv
python data/eicu.py            --raw-dir /data/eicu-crd    --out /data/processed/eicu
python data/physionet_2012.py  --raw-dir /data/cinc2012    --out /data/processed/cinc2012
python data/mimic_cxr.py       --raw-dir /data/mimic-cxr   --out /data/processed/mimic_cxr
```

Each ETL produces a per-site directory with the following structure:

```
processed/<site>/
├── splits/{train,val,test}.parquet
├── codes.parquet            # ICD/LOINC/RxNorm tokens
├── notes.parquet            # de-identified clinical notes
├── waveforms/               # 1-min-resampled vitals (Parquet, one file/encounter)
└── images/                  # 224×224 JPEG, when present
```

### 4. Launch the federated SSL pre-training

We use [Flower 1.10](https://flower.dev) for federated transport. You can run all three clients on a single machine for development or on separate nodes in production.

```bash
# server
python -m src.federated.server --config configs/ssl/pretrain.yaml &

# clients
python -m src.federated.client --site mimic_iv --config configs/ssl/pretrain.yaml &
python -m src.federated.client --site eicu     --config configs/ssl/pretrain.yaml &
python -m src.federated.client --site cinc2012 --config configs/ssl/pretrain.yaml &
wait
```

Pre-training takes ~41 h wall-clock on 4×A100-40GB at (σ=1.0, q=0.01, T=1500 rounds), arriving at (ε=2.0, δ=10⁻⁵). The shared global checkpoint lands in `release/checkpoints/ssl_pretrained.pt`.

### 5. Fine-tune for a downstream task

```bash
python -m src.train_finetune \
        task=mortality \
        ssl_ckpt=release/checkpoints/ssl_pretrained.pt \
        seed=0
```

Available tasks: `mortality`, `sepsis`, `readmission`, `los`, `phenotyping`.

### 6. Evaluate

```bash
python -m src.eval \
        task=mortality \
        ckpt=runs/finetune/mortality_seed0/best.pt
```

---

## Reproduce Table IV (paper main results)

```bash
bash scripts/reproduce_table_iv.sh
```

This script:

1. Pre-trains the federated multi-modal encoder under DP-SGD (σ=1.0, ε≈2).
2. Fine-tunes 5 seeds × 5 tasks = 25 runs.
3. Aggregates means/stds and prints a formatted table identical to Table IV in the paper.

A trained checkpoint is also published on Hugging Face: [`sve-research/FedHealth-SSL`](https://huggingface.co/sve-research/FedHealth-SSL) for users who want to skip pre-training.

---

## Differential-Privacy Details

We use [Opacus 1.5](https://opacus.ai) with **adaptive L₂ clipping** (median heuristic, Andrew et al., 2021) and a **Rényi-DP accountant**. The default schedule yields:

```
σ = 1.0     (Gaussian noise multiplier)
q = 0.01    (Poisson sampling rate, B/N)
T = 1500    (global communication rounds)
E = 4       (local epochs per round)
⇒ (ε = 2.0, δ = 1e-5)   per encounter
```

The proof for Equation (3) of the paper (convergence under DP-SGD with momentum and partial client participation) is at `docs/proofs/convergence.pdf`; the Rényi-DP accountant proof is at `docs/proofs/dp_accountant.pdf`.

---

## ML Reproducibility Checklist v2.0

| Section | Item | Y/N | Where |
|:--|:--|:--:|:--|
| Models & Algorithms | Mathematical setting, algorithm, model | Y | Paper §III; `src/encoder` |
| | Assumptions | Y | Paper §III-A |
| | Complexity analysis | Y | Paper §III-E |
| Theoretical Claims | Statement of claim | Y | Paper §III-E |
| | Complete proof | Y | `docs/proofs/dp_accountant.pdf` |
| Datasets | Statistics | Y | Paper Table II; `data/*.py` |
| | Train / val / test splits | Y | `data/<site>/splits/*.parquet` |
| | Pre-processing & exclusions | Y | Paper §IV-A; `data/*.py` |
| | Downloadable link | Y | This README |
| | Data-collection process for new data | N/A | Existing public data only |
| Code | Dependencies | Y | `environment.yml`, `Dockerfile` |
| | Training code | Y | `src/train_ssl.py`, `src/train_finetune.py` |
| | Evaluation code | Y | `src/eval.py` |
| | Pre-trained models | Y | `release/checkpoints` (HF Hub) |
| | README with results & commands | Y | This file |
| Experimental Results | Hyper-parameter range & selection | Y | `configs/`; Optuna study under `scripts/optuna/` |
| | # Training / eval runs | Y | 5 seeds; reported in Tables IV–VII |
| | Definition of metrics | Y | Paper §IV-B; `src/metrics.py` |
| | Central tendency + variation | Y | Tables IV–VII; Figs. 4–6 |
| | Average runtime / energy | Y | 41 h wall, 11.7 kWh per pre-training |
| | Computing infrastructure | Y | 4×A100-40GB, 256 GB RAM, Ubuntu 22.04 |

---

## Citation

```bibtex
@inproceedings{veerappampalayam2026fedhealthssl,
  title     = {FedHealth-SSL: A Federated Self-Supervised Multi-Modal Framework with Differential Privacy
               for Clinical Risk Prediction on Electronic Health Records},
  author    = {Sathishkumar Veerappampalayam Easwaramoorthy},
  booktitle = {Proc. IEEE International Conference on Data Mining (ICDM)},
  year      = {2026},
  publisher = {IEEE}
}
```

---

## License

Code is released under **Apache-2.0**. Pre-trained checkpoints are released under **CC-BY-NC 4.0** for non-commercial research only — clinical / commercial use requires permission and a Data Use Agreement.

## Contact

Sathishkumar Veerappampalayam Easwaramoorthy — School of Engineering and Technology, Sunway University, Bandar Sunway, Selangor, Malaysia. <srisathishkumarve@gmail.com>
