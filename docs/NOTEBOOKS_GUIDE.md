# Notebooks Guide & Workflow Roadmap

This document outlines the sequential research notebook pipeline for the study.

---

## 1. Notebook Pipeline Overview

```mermaid
flowchart TD
    subgraph Phase 1: Exploration
        E1[01_exploration/squad_exploration.ipynb]
        E2[01_exploration/techqa_exploration.ipynb]
        E3[01_exploration/adversarialqa_exploration.ipynb]
    end

    subgraph Phase 2: Preprocessing
        P1[02_data_preprocessing/squad_preprocessing.ipynb]
        P2[02_data_preprocessing/techqa_preprocessing.ipynb]
        P3[02_data_preprocessing/adversarialqa_preprocessing.ipynb]
    end

    subgraph Phase 3: Modeling & Evaluation
        B[03_baseline_experiments.ipynb]
        DA[04_domain_adaptation.ipynb]
        DS[05_data_scarcity.ipynb]
        AR[06_adversarial_robustness.ipynb]
    end

    subgraph Phase 4: Synthesis
        CA[07_comparative_analysis.ipynb]
    end

    E1 --> P1
    E2 --> P2
    E3 --> P3

    P1 --> B
    P2 --> DS
    P2 --> DA
    P2 --> AR

    B --> CA
    DA --> CA
    DS --> CA
    AR --> CA
```

---

## 2. Directory & Notebook Details

### `notebooks/01_exploration/` (Data Discovery & Quality Checks)
- **`squad_exploration.ipynb`**: Evaluates SQuAD 2.0 distributions, answerable vs. unanswerable ratio, context lengths, and validates character start/end offsets.
- **`techqa_exploration.ipynb`**: Analyzes IBM TechQA training/dev sets, the 800k+ Technotes corpus, domain vocabulary distribution, and Technote length statistics.
- **`adversarialqa_exploration.ipynb`**: Inspects AdversarialQA subsets (`adversarialQA`, `dbert`, `dbidaf`, `droberta`), model-in-the-loop annotations, and test split constraints.

### `notebooks/02_data_preprocessing/` (Tokenization & Span Alignment)
- **`squad_preprocessing.ipynb`**:
  - Creates stratified, reproducible training subsets: 1%, 5%, 10%, and full validation split.
  - Applies sliding-window chunking (`max_length=384`, `doc_stride=128`).
  - Maps character answer spans to token positions using Hugging Face FastTokenizers.
  - Exports tokenized tensors for BERT, RoBERTa, DeBERTa, and DistilBERT into `data/processed/squad2/tokenized/`.
- **`techqa_preprocessing.ipynb`** audits annotations, prepares labelled tables, and checks question and document overlap. Step 14 parses the broader corpus for the document audit. Step 15 attaches the original release text that the labelled offsets refer to and records `SPAN_STATUS` in the output. The handoff retains both answerable and unanswerable records.
- **`adversarialqa_preprocessing.ipynb`** prepares model-specific tokenized features for the audited AdversarialQA dataset. Its use as a secondary reference remains open.

### Experimental stages (03–07)

| Stage | Notebook status | Working entry point or dependency |
| --- | --- | --- |
| 03 · Baseline | BERT prototype with a training and validation-loss loop | [Baseline notebook](../notebooks/03_baseline_experiments.ipynb). Full run, per-question prediction decoding, and benchmark scoring are pending. |
| 04 · Domain adaptation | Notebook scaffold | [Corpus preparation](../scripts/techqa/prepare_dapt_corpus.py) and [DAPT runner](../experiments/domain_adaptation/run_dapt.py). TAPT is a separate workstream. |
| 05 · Data scarcity | Notebook scaffold | [Split generator](../scripts/techqa/create_few_shot_splits.py) and [QA dispatcher](../experiments/data_scarcity/run_qa.py). The dispatcher calls the agreed downstream QA runner. |
| 06 · Robustness | Notebook scaffold | [TechQA perturbations](../scripts/adversarial/create_techqa_perturbations.py) and [paired scoring](../experiments/adversarial/score_robustness.py). |
| 07 · Comparative analysis | Notebook scaffold | [Run inventory](../experiments/data_scarcity/run_qa.py) and [paired statistics](../experiments/adversarial/compare_robustness.py). Final synthesis needs verified predictions. |

See the [TechQA experiment workflow](TECHQA_EXPERIMENT_WORKFLOW.md) for commands and file formats.

---

## 3. Working Directory & Path Safety

Start commands from the repository root and use the project's virtual environment as the notebook kernel. Notebook working directories depend on the editor. The BERT baseline currently expects `notebooks/` as its working directory. TechQA handoff Step 15 resolves the repository from either the root or its notebook folder, and Step 14 writes its audit outputs under the repository's `data/processed/TechQA/`.

Saved notebook output is a record of an earlier execution. When an output and the current source disagree, rerun the relevant cells and inspect the new artifact before reporting results.
