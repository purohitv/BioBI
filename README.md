# BioBI: Measuring Behavioral Repeatability, Portability, and Temporal Stability in Cloned MARL Agents

Archival code, preregistration, notebooks, figures, and verified seed-level datasets accompanying:

> **Measuring Behavioral Repeatability, Portability, and Temporal Stability in Cloned MARL Agents**  
> Vikram Purohit, Suyog Ingle, Kunal Vichave, and Poonam Chaudhari  
> Department of Master of Computer Applications (MCA), Gokhale Education Society's R. H. Sapat College of Engineering, Management Studies & Research, Nashik, Maharashtra, India.

## Repository Structure

```text
BioBI/
├── biorl_core_v4.py            # Locked v4.0 environment & recurrent PPO architecture
├── STUDY_PROTOCOL_v4.md        # Timestamped preregistered v4 confirmatory protocol (Oct 27, 2026)
├── reproduce_paper.py          # Standalone script verifying all paper tables from data/*.csv
├── requirements.txt            # Python dependencies
├── data/                       # Seed-level verified CSV datasets (9 master tables)
├── figures/                    # Vector PDF publication figures (Figures 1–4)
├── notebooks/                  # Complete Google Colab training, evaluation & audit notebooks
│   ├── 01_v4_Core_Module_and_Tests.ipynb
│   ├── 02_v4_Developmental_Training.ipynb
│   ├── 03_v4_Sham_and_Swap_Continuation.ipynb
│   ├── 04_v4_Frozen_Policy_Evaluation.ipynb
│   ├── 05_v4_Confirmatory_Analysis.ipynb
│   ├── v5_01_reanalysis_cpu.ipynb
│   ├── v5_02_testretest_noise_floor.ipynb
│   ├── v5_03_learning_gate_T4.ipynb
│   ├── v5_03b_learning_gate_T4.ipynb
│   ├── v5_04_final_checkpoint_crossplay.ipynb
│   ├── v5_05_variance_dyads_stability.ipynb
│   ├── v5_06_solo_control_and_extension.ipynb
│   ├── v5_06a_backup_ckpt_51200.ipynb
│   ├── v6_00_risk_gate.ipynb
│   ├── v6_01_stage1_scale_and_stability.ipynb
│   ├── v6_02_crystallization_complete.ipynb
│   └── v6_03_final_audit_checks.ipynb
└── paper/
    └── main.tex                # LaTeX source for archival preprint
```

## Artifact Provenance

* **Core engine:** `biorl_core_v4.py` (version `v4.0`)
* **Verified SHA-256 digest:**  
  `1464b4081998b41f8674ed753dbedc6d77649781f792c8755463aa689afc36f5`

## Quick-Start Table Verification

To reproduce all summary statistics and tables reported in the paper directly from the archived CSV files:

```bash
pip install -r requirements.txt
python reproduce_paper.py
```

## License

Released under the MIT License (see `LICENSE`).
