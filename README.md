# BridgeFlow-Pep

Official PyTorch implementation of **BridgeFlow-Pep: Enhancing *De Novo* Full-Atom Peptide Design via Physics-Aware Multimodal Flow and Pre-Decode Trajectory Screening**.

## Framework Overview

![BridgeFlow-Pep Overview](assets/overview.png)

**BridgeFlow-Pep** couples a physics-aware multimodal latent flow generator with **Velocity-Aware Hallucination Rejection (VAHR)**, a training-free pre-decode trajectory screening engine requiring no prior hotspot annotations:

- **Physics-Aware Multimodal Latent Flow**: Synchronizes discrete residue identities with continuous residue-level 3D poses and conformational embeddings inside an SE(3)-equivariant EPT backbone, supervised by **Size-Aware Anisotropic Interface Physics (AIP)** (peptide-chain continuity, hotspot-weighted pocket–peptide contact geometry, Chothia residue-volume steric repulsion, and an auxiliary cross-interface contact head).
- **Hybrid Co-Evolutionary Sampling (`350 ODE + 150 Flow-SDE`)**: Combines deterministic optimal-transport ODE trajectories with intermediate-window stochastic exploration and light discrete sequence re-masking to expand subpocket coverage without disturbing terminal convergence.
- **Pre-Decode VAHR Trajectory Screening (`500 -> 100`)**: Evaluates late-stage velocity curvature, endpoint drift, Chothia-radius surface packing, and learned hotspot contact scoring *prior* to full-atom reconstruction—pruning `80%` of frustrated trajectories in `~0.044 s/target` before decoding, cutting both full-atom `IterVAE` decoding and downstream `FastRelax` evaluation workloads by `80%`, and transferring plug-and-play to external latent generators without retraining.

---

## Repository Structure

```text
BridgeFlow-Pep/
├── assets/
│   ├── overview.png                      # Framework architecture diagram
│   └── vocab_steric_radii.pt             # Residue-volume-derived effective van der Waals radii
├── benchmarks/
│   ├── benchmark_splits_and_strata.json  # LNR-59/34, TimeSplit-33 & disjoint validation split IDs
│   └── timesplit_2024_26/
│       └── manifest.json                 # Metadata & homology audit for 36 non-homologous targets
├── configs/
│   ├── inference/
│   │   ├── bridgeflow_vahr.yaml          # Flagship 500 -> 100 hybrid VAHR screening settings
│   │   ├── bridgeflow_base_ode.yaml      # Unfiltered 100-trajectory ODE baseline settings
│   │   └── custom_target_demo.yaml       # Template-based custom PDB generation example
│   └── train/
│       ├── train_itervae.yaml            # Full-atom conditional iterative autoencoder pretraining
│       ├── train_stage1.yaml             # Stage 1 multimodal flow pretraining (PepBench + ProtFrag)
│       ├── train_stage2_aip.yaml         # Stage 2 Size-Aware Anisotropic Interface Physics fine-tuning
│       ├── train_stage1_no_aip.yaml      # Stage 1 pure multimodal flow ablation (without AIP)
│       └── train_stage2_no_aip.yaml      # Stage 2 pure multimodal flow ablation (without AIP)
├── examples/
│   └── 9j5e.pdb                          # Example unseen 2025 WD40 receptor-peptide crystal complex
├── models/
│   ├── GenModel/bridgeflow.py            # BridgeFlowNet, BridgeFlowGenerator, BridgeFlowMolDesign
│   └── IterVAE/model.py                  # Full-atom CondIterAutoEncoder
├── vahr/
│   ├── signals.py                        # Pre-decode velocity curvature, drift & interface packing signals
│   └── selector.py                       # Two-stage VAHR gate, conformer clustering & selective decoding
├── scripts/
│   ├── data_process/                     # Dataset mmap construction, latent caching & TimeSplit curation
│   └── metrics/evaluate_benchmark.py     # Unified geometry, stereochemistry, JSD & PyRosetta dG evaluation
├── design_pocket.py                      # Single-target raw PDB de novo peptide design + VAHR CLI
├── generate.py                           # Benchmark inference CLI (LNR-93 & TimeSplit-2024/26)
└── train.py                              # Unified training CLI
```

---

## Environment Setup

### 1. Create Conda Environment

Validated on Linux (Ubuntu 20.04 / 22.04), CUDA 11.7, Python 3.9, and PyTorch 1.13.1:

```bash
git clone https://github.com/TrustMATIC-Lab/BridgeFlow-Pep.git
cd BridgeFlow-Pep
conda env create -f env.yaml
conda activate bridgeflow
```

### 2. Optional: PyRosetta (for Calculated Interface Binding Energy Evaluation)

Structural, sequence, dihedral JSD, diversity, covalent peptide-bond integrity, and heavy-atom clash metrics (`--mode fast`) run out of the box without PyRosetta. To compute 3-repeat `FastRelax` calculated interface binding energies in Rosetta Energy Units (REU: $\Delta G_{\min}$, $\Delta G_{\text{med}}$, blind Top-$K$ $\Delta G$, and $\text{IMP}\%$, `--mode full`), install [PyRosetta](https://www.pyrosetta.org/downloads) under an academic license:

```bash
pip install pyrosetta-installer
python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"
```

---

## Model Weights and Processed Benchmarks

Pretrained clean `state_dict` model checkpoints, processed benchmark/training datasets, and generated complex structures are publicly hosted on Hugging Face at [LiangL01/BridgeFlow-Pep](https://huggingface.co/datasets/LiangL01/BridgeFlow-Pep) (DOI: [10.57967/hf/12546](https://doi.org/10.57967/hf/12546)):

| Archive File | Description |
| :--- | :--- |
| `bridgeflow_pep.pt` | Flagship **BridgeFlow-Pep** checkpoint (Stage 2 AIP fine-tuned, includes frozen `IterVAE`) |
| `bridgeflow_pep_stage1.pt` | Stage 1 pretrained multimodal flow checkpoint |
| `bridgeflow_pep_no_aip.pt` | Controlled Stage 2 multimodal flow checkpoint without AIP ($\lambda_{\text{AIP}} = 0$) |
| `itervae.pt` | Standalone frozen full-atom `CondIterAutoEncoder` checkpoint |
| `eval_benchmarks.tar.gz` | Processed **LNR-93** (`93` targets) and **TimeSplit-2024/26** (`36` `<30%` non-homologous crystal targets + raw PDBs) |
| `benchmark_splits_and_strata.json` | Target-ID manifests for `LNR-59/34`, `TimeSplit-33`, and the `110`-complex disjoint validation split |
| `train_latent_caches.tar.gz` | Precomputed deterministic `IterVAE` latent caches (`PepBench` + `ProtFrag`) and cluster splits for fast training |
| `train_processed_mmap.tar.gz` | Full-atom processed mmap archives (`PepBench` + `ProtFrag`) for training from raw graphs |
| `results_bridgeflow_lnr93.tar.gz` | Generated complexes and evaluations on **LNR-93** (`seed_9`: `BridgeFlow-Pep_VAHR`, `Base_ODE`, `Stage1_ODE`, `Stage2_FlowSDE`) |
| `results_bridgeflow_timesplit.tar.gz` | Generated complexes and evaluations on **TimeSplit-2024/26** (`seed_9`: `BridgeFlow-Pep_VAHR`, `Base_ODE`, `Random100`, `Stage2_FlowSDE`) |

Place downloaded checkpoints under `./checkpoints/` and extract `eval_benchmarks.tar.gz` into `./datasets/peptide/`:

```bash
mkdir -p checkpoints datasets/peptide
tar -xzf eval_benchmarks.tar.gz -C datasets/peptide
```

Expected layout for benchmark evaluation:

```text
checkpoints/
├── bridgeflow_pep.pt
├── bridgeflow_pep_stage1.pt
├── bridgeflow_pep_no_aip.pt
└── itervae.pt
datasets/peptide/
├── LNR/processed/
└── TimeSplit_2024_26/
    ├── manifest.json
    ├── pdbs/
    └── processed/
```

---

## Quick Start

### 1. *De Novo* Design on Any Single Target PDB (`design_pocket.py`)

Design and rank `100` full-atom peptide binders (screened via pre-decode VAHR from `350 ODE + 150 Flow-SDE` trajectories) directly from any receptor–peptide complex PDB:

```bash
python design_pocket.py \
  --pdb examples/9j5e.pdb \
  --receptor_chains A \
  --peptide_chain B \
  --ckpt checkpoints/bridgeflow_pep.pt \
  --save_dir results/demo_9j5e \
  --gpu 0
```

Outputs in `results/demo_9j5e/`:
- `ranked_candidates.csv`: All 100 decoded candidates sorted by ascending pre-decode VAHR score (`rank`, `vahr_score`, `sequence`, sampling `regime`, and full-atom `pdb_path`).
- `candidates/9j5e/*.pdb`: Unrelaxed full-atom receptor–peptide complex structures.
- `design_summary.json`: Pocket metadata and wall-clock runtime breakdown.

### 2. Reproduce Benchmark Generation (LNR-93 & TimeSplit-2024/26)

Run **BridgeFlow-Pep + VAHR** (`500 -> 100` hybrid pre-decode screening, `seed=9`):

```bash
# Benchmark 1: LNR-93 (93 targets x 100 prioritized candidates)
python generate.py \
  --dataset ./datasets/peptide/LNR/processed \
  --ckpt ./checkpoints/bridgeflow_pep.pt \
  --mode vahr \
  --seed 9 \
  --save_dir ./results/lnr93_bridgeflow_vahr \
  --gpu 0

# Benchmark 2: TimeSplit-2024/26 (36 non-homologous targets x 100 prioritized candidates)
python generate.py \
  --dataset ./datasets/peptide/TimeSplit_2024_26/processed \
  --ckpt ./checkpoints/bridgeflow_pep.pt \
  --mode vahr \
  --seed 9 \
  --save_dir ./results/timesplit_bridgeflow_vahr \
  --gpu 0
```

To run unfiltered **BridgeFlow-Pep Base** (`100 -> 100` ODE or Flow-SDE ablations), pass `--mode ode` or `--mode sde` (or supply `--config configs/inference/bridgeflow_vahr.yaml` / `--config configs/inference/bridgeflow_base_ode.yaml`).

### 3. Evaluate Generated Candidates

```bash
# Fast structural, covalent peptide-bond, heavy-atom clash, JSD & diversity evaluation (~90s)
python scripts/metrics/evaluate_benchmark.py eval \
  --run_dir ./results/lnr93_bridgeflow_vahr \
  --mode fast \
  --workers 8

# Full structural + calculated interface binding energy evaluation (3-repeat PyRosetta FastRelax dG & blind Top-K dG)
python scripts/metrics/evaluate_benchmark.py eval \
  --run_dir ./results/lnr93_bridgeflow_vahr \
  --mode full \
  --workers 8
```

#### Reference Benchmark Results (`BridgeFlow-Pep + VAHR`, `seed=9`, `500 -> 100`)

`summary_full.json` reports both main-text benchmark metrics (Tables 2–4) and supplementary metrics (`DockQ`, `Clash_inner`, `Heavy_Clash_out`, and `Diversity` in SI Tables S2–S5):

| Benchmark | AAR (%)<br>`AAR` | C-RMSD (Å)<br>`C_RMSD` | L-RMSD (Å)<br>`L_RMSD` | $\Delta G_{\min}$ (REU)<br>`dG` | $\Delta G_{\text{med}}$ (REU)<br>`dG_med` | IMP (%)<br>`IMP` | Top-5 / Top-10 $\Delta G$ (REU)<br>`Top5_dG` / `Top10_dG` | PepBond (%)<br>`PepBond_Valid` | $\text{Clash}_{\text{out}}$ (%)<br>`Clash_outer` | $\text{Heavy}_{\text{in}}$ (%)<br>`Heavy_Clash_in` | $\text{JSD}_{\text{bb}}$ / $\text{JSD}_{\text{sc}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LNR-93** (`n=93`) | `40.18` | `1.74` | `0.82` | `-36.55` | `-16.62` | `46.24` | `-26.65` / `-29.71` | `99.01` | `0.79` | `1.90` | `0.203` / `0.165` |
| **TimeSplit-2024/26** (`n=36`) | `36.20` | `2.55` | `1.56` | `-35.99` | `-16.17` | `38.89` | `-26.35` / `-30.16` | `98.18` | `0.99` | `2.06` | `0.211` / `0.169` |

---

## Data Preparation from Raw Structures

The pre-packaged Hugging Face archives (`eval_benchmarks.tar.gz`, `train_latent_caches.tar.gz`, and `train_processed_mmap.tar.gz`) are sufficient for direct inference, evaluation, and training. Follow the steps below only if you wish to rebuild all binary `mmap` datasets and latent caches from raw crystal PDB files from scratch.

### 1. Download Raw `LNR`, `PepBench`, and `ProtFrag` PDB Structures

The raw protein–peptide complex structures for **LNR** (`93` test complexes), **PepBench** (`~6K` training/validation complexes, peptide length `4–25 aa`), and **ProtFrag** (`~70K` monomer pocket–fragment pairs) are publicly hosted on [Zenodo (`10.5281/zenodo.13373108`)](https://zenodo.org/records/13373108):

```bash
export PREFIX=./datasets/peptide
mkdir -p "$PREFIX"

# 1) LNR-93 test set
wget "https://zenodo.org/records/13373108/files/LNR.tar.gz?download=1" -O "${PREFIX}/LNR.tar.gz"
tar -xzf "${PREFIX}/LNR.tar.gz" -C "$PREFIX"

# 2) PepBench training & validation set
wget "https://zenodo.org/records/13373108/files/train_valid.tar.gz?download=1" -O "${PREFIX}/pepbench.tar.gz"
tar -xzf "${PREFIX}/pepbench.tar.gz" -C "$PREFIX"
mv "${PREFIX}/train_valid" "${PREFIX}/pepbench"

# 3) ProtFrag monomer fragment corpus
wget "https://zenodo.org/records/13373108/files/ProtFrag.tar.gz?download=1" -O "${PREFIX}/ProtFrag.tar.gz"
tar -xzf "${PREFIX}/ProtFrag.tar.gz" -C "$PREFIX"
```

### 2. Build Processed `mmap` Archives from Raw PDBs

Extract `10 Å` binding pockets and construct binary `processed/` (`data.bin` + `index.txt`) archives and split indices:

```bash
export PREFIX=./datasets/peptide

# LNR-93 test set (removing HETATM records)
python scripts/data_process/pepbench.py \
  --index "${PREFIX}/LNR/test.txt" \
  --out_dir "${PREFIX}/LNR/processed" \
  --remove_het

# PepBench training, validation, and non-standard residue splits
python scripts/data_process/pepbench.py \
  --index "${PREFIX}/pepbench/all.txt" \
  --out_dir "${PREFIX}/pepbench/processed"

python scripts/data_process/transform_index.py \
  --train_index "${PREFIX}/pepbench/train.txt" \
  --valid_index "${PREFIX}/pepbench/valid.txt" \
  --all_index_for_non_standard "${PREFIX}/pepbench/all.txt" \
  --processed_dir "${PREFIX}/pepbench/processed"

# ProtFrag corpus
python scripts/data_process/pepbench.py \
  --index "${PREFIX}/ProtFrag/all.txt" \
  --out_dir "${PREFIX}/ProtFrag/processed"
```

### 3. Curate `TimeSplit-2024/26` from RCSB PDB

> **Note:** Raw crystal PDBs (`TimeSplit_2024_26/pdbs/*.pdb`), homology audit metadata (`manifest.json`), and `processed/` archives for all `36` targets are already bundled in `eval_benchmarks.tar.gz`. To re-run automated RCSB PDB querying, `<30%` receptor sequence-identity filtering (against `PepBench`, `LNR`, and internal targets), raw PDB downloading, and `mmap` construction:

```bash
python scripts/data_process/curate_timesplit_2024_26.py \
  --data_dir ./datasets/peptide \
  --out_dir ./datasets/peptide/TimeSplit_2024_26
```

### 4. Build Deterministic `IterVAE` Latent Training Caches

Precompute deterministic residue-level latents (`Zh`, `Zx`), packed graph tensors (`./cache/*.pt`), and effective amino-acid steric radii (`./cache/vocab_steric_radii.pt`):

```bash
python scripts/data_process/build_latent_cache.py \
  --data_dir ./datasets/peptide \
  --itervae_ckpt ./checkpoints/itervae.pt \
  --cache_dir ./cache \
  --gpu 0
```

---

## Training from Scratch

Once `./cache/*.pt` and `./datasets/peptide/pepbench/*.cluster` are in place (either extracted from `train_latent_caches.tar.gz` or built via Step 4 above):

```bash
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1

# Optional Step 0: Pretrain the full-atom conditional iterative autoencoder (IterVAE)
python train.py --gpus 0 --config configs/train/train_itervae.yaml

# Stage 1: Large-scale multimodal flow pretraining on PepBench + ProtFrag
python train.py --gpus 0 --config configs/train/train_stage1.yaml

# Stage 2: Size-Aware Anisotropic Interface Physics (AIP) fine-tuning
# (Defaults to ./checkpoints/bridgeflow_pep_stage1.pt; override --load_ckpt if training Stage 1 from scratch)
python train.py --gpus 0 --config configs/train/train_stage2_aip.yaml \
  --load_ckpt ./ckpts/bridgeflow_stage1/version_0/checkpoint/best.pt
```

---

## Citation

If you find **BridgeFlow-Pep** or **VAHR** useful in your research, please cite:

```bibtex
@article{li2026bridgeflow,
  title={BridgeFlow-Pep: Enhancing De Novo Full-Atom Peptide Design via Physics-Aware Multimodal Flow and Pre-Decode Trajectory Screening},
  author={Li, Liang and Gu, Wenli and You, Xiaoyu and Du, Lei and Xie, Jingli and Jiang, Qingchao},
  year={2026}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
