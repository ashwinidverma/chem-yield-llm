# chem-yield-llm

Predicting chemical reaction yields with fine-tuned language models, and using those predictions to choose the next experiment in a simulated self-driving lab.

**Dataset:** Buchwald–Hartwig high-throughput experimentation data (Ahneman et al., *Science* 2018): 3,955 Pd-catalysed C–N couplings with measured yields.

## Roadmap

| Step | What | Skills | Status |
|---|---|---|---|
| 0 | Colab pipeline, LoRA smoke test, checkpoint/resume | LLM fine-tuning setup | 🟡 in progress |
| 1 | Baselines: RDKit fingerprints + XGBoost, GNN, with uncertainty | World models | ⬜ |
| 2 | LoRA fine-tune of Qwen2.5 on reaction SMILES → yield | LLM post-training, PyTorch | ⬜ |
| 3 | Closed-loop Bayesian optimisation using the yield model | BO / active learning, world models | ⬜ |
| 4 | Distil the LLM into a small fast student | Distillation | ⬜ |
| 5 | Multi-GPU training (DDP, FSDP/DeepSpeed) on 2×T4 | Distributed training | ⬜ |
| 6 | GRPO with RDKit-verifiable rewards (optional) | RL post-training | ⬜ |

## Results

_Filled in as each step completes. All models are evaluated on the same fixed split (`seed=42`, 10% test)._

| Model | Split | R² | MAE (%) |
|---|---|---|---|
| — | — | — | — |

## Repository layout

```
configs/      experiment settings (one YAML per step)
src/chem_yield/  reusable code: data loading, splits, prompts
notebooks/    Colab notebooks, one per step
results/      metrics and plots per step
tests/        unit tests (run: pytest)
```

## Reproduce

1. Open `notebooks/step0_colab_setup.ipynb` in Google Colab with a T4 GPU.
2. Run all cells. Checkpoints are saved to Google Drive, so training resumes after a disconnect.

Local tests (no GPU needed):

```bash
pip install -r requirements.txt
pytest
```

## Data source

Ahneman, D. T. et al. *Predicting reaction performance in C–N cross-coupling using machine learning.* Science 360, 186–190 (2018). Data file from [rxn4chemistry/rxn_yields](https://github.com/rxn4chemistry/rxn_yields).
