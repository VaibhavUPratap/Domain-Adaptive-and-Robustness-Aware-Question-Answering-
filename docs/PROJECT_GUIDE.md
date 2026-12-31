# Project Architecture & Repository Guide

**Domain-Adaptive and Robustness-Aware Question Answering**  
A Comparative Study of Fine-Tuned BERT Variants Under Data-Scarce and Adversarial Conditions.

---

## 1. Directory Structure

```text
Domain-Adaptive-and-Robustness-Aware-Question-Answering-/
├── configs/                  # Experiment, model, and dataset configuration files
│   ├── dataset_config.yaml   # Dataset sources, formats, and paths
│   ├── experiment_config.yaml# Seed, data budget fractions, and dimensions
│   └── model_config.yaml     # Model architectures, tokenizers, and checkpoints
├── data/                     # Dataset sources and derived artifacts
│   ├── raw/                  # Pristine source datasets
│   │   ├── TechQA/           # IBM TechQA corpus and QA annotations
│   │   ├── squad_v2/         # General-domain SQuAD 2.0 Parquet files
│   │   └── adversarial_qa/   # AdversarialQA splits (dbert, dbidaf, droberta, advQA)
│   ├── processed/            # Cleaned, stratified, and tokenized datasets
│   │   ├── squad2/           # Processed subsets (1%, 5%, 10%, val) & tokenized/
│   │   ├── adversarial_qa/   # General-domain robustness preprocessing
│   │   └── TechQA/           # Supervised handoff, DAPT corpus, few-shot manifests
│   ├── adversarial/          # Generated adversarial perturbations & stress tests
│   └── download_datasets.py  # Automated downloader script for public benchmarks
├── docs/                     # Study planning, literature review, and audit documentation
│   ├── PROJECT_GUIDE.md      # Repository architecture and directory standards (this file)
│   ├── NOTEBOOKS_GUIDE.md    # Guide to exploratory, preprocessing, and experiment notebooks
│   ├── PROJECT_COMPLETION_STATUS.md # Live project milestone and progress report
│   ├── literature_review.md  # Comprehensive extractive QA & domain adaptation review
│   ├── methodology.md        # Experimental methodology and evaluation framework
│   ├── TECHQA_EXPERIMENT_WORKFLOW.md # Commands, artifacts, and evaluation contracts
│   ├── dataset_audit.md      # PyArrow verification of raw dataset schemas and offsets
│   └── dataset_analysis.md   # Analysis of dataset distributions and answerability
├── experiments/              # Experiment entry points grouped by research dimension
│   ├── baseline/             # Standard general-domain extractive QA fine-tuning
│   ├── domain_adaptation/    # DAPT MLM pretraining + technical transfer
│   ├── data_scarcity/        # Label-budget runs and shared QA handoff
│   └── adversarial/          # Adversarial evaluation and perturbation testing
├── notebooks/                # Numbered progression of research notebooks
│   ├── 01_exploration/       # Dataset discovery and EDA (squad, techqa, adversarialqa)
│   ├── 02_data_preprocessing/# Preprocessing, sliding window chunking, tokenization
│   ├── 03_baseline_experiments.ipynb # Baseline model fine-tuning and evaluation
│   ├── 04_domain_adaptation.ipynb    # DAPT and domain transfer experiments
│   ├── 05_data_scarcity.ipynb        # Data scarcity scaling curves
│   ├── 06_adversarial_robustness.ipynb# Adversarial stress tests
│   └── 07_comparative_analysis.ipynb # Results synthesis and cross-model comparison
├── results/                  # Generated metrics, comparison tables, and figures
│   ├── metrics/              # JSON/CSV evaluation outputs (EM, F1, latency)
│   ├── comparison/           # Run inventory and paired statistics
│   ├── predictions/          # Saved question-level predictions
│   ├── logs/                 # Local execution records
│   └── plots/                # High-resolution figures for paper manuscript
├── scripts/                  # Standalone CLI tools for inspection and validation
│   ├── adversarial/          # Verification scripts for AdversarialQA
│   ├── squad2.0/             # Verification scripts for SQuAD 2.0
│   └── techqa/               # Corpus quality & Technotes extraction scripts
├── src/                      # Modular Python package for core logic
│   ├── data/                 # Dataset loaders and schema definitions
│   ├── preprocessing/        # FastTokenizer offset mapping & sliding window logic
│   ├── training/             # PyTorch / HF Trainer pipelines & training loops
│   ├── evaluation/           # Exact Match (EM) & Macro F1 metric computation
│   ├── domain_adaptation/    # MLM masking & continual pretraining
│   ├── data_scarcity/        # Stratified subset samplers & few-shot harnesses
│   ├── adversarial/          # Perturbation generators (typo, distractor, paraphrase)
│   └── utils/                # Reproducibility seeds, logging, and I/O helpers
├── models/                   # Local checkpoints
├── tests/                    # Automated unit and integration checks
├── .gitignore                # Ignores local data, pilots, caches, and weights
├── requirements.txt          # Python environment dependencies
└── README.md                 # Project introduction and quick-start instructions
```

---

For TechQA domain adaptation, data scarcity, and robustness commands, see the [TechQA experiment workflow](TECHQA_EXPERIMENT_WORKFLOW.md).

## 2. Path and artifact conventions

- Run Python module commands from the repository root. Notebooks can discover that root by looking for `configs/dataset_config.yaml` in the current directory and its parents. This works when a contributor renames their checkout.
- Save derived corpora, training subsets, and tokenizer caches under `data/processed/`. Put generated perturbations under `data/adversarial/`.
- Keep the run ID with the checkpoint, prediction file, metrics, and logs. Store checkpoint weights under `models/`. Use `results/` for concise metrics, comparisons, and figures.
- Raw TechQA files, local pilots, caches, and checkpoints are ignored. Some existing public-benchmark Parquet and preprocessing outputs are tracked. See the [dataset guide](../data/README.md) before adding large artifacts.
- Use a new output directory when rerunning a Python experiment command. Keeping each run's outputs separate makes it possible to reconcile hashes and assignments.
