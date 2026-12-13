# Parameter-Efficient Fine-Tuning of BERT with Nature-Inspired Search

Course project for **Nature Inspired Computation (DSAI403), Project 18**, Zewail City of Science and Technology.

We fine-tune `bert-base-uncased` for sentiment classification and use nature-inspired search to choose the Transformer-specific hyperparameters: how many top layers to unfreeze, the base learning rate, the layer-wise learning-rate decay, and the attention and hidden dropout. The goal is a model that matches a fully fine-tuned baseline on F1 while training far fewer parameters.

Baseline (no search): full fine-tuning, learning rate 2e-5, dropout 0.1, 5 epochs, 109.5M trainable parameters.

## Search space (5 dimensions)

| Hyperparameter | Range |
| --- | --- |
| base learning rate | 1e-5 to 3e-4 (log scale) |
| unfrozen top layers | 0, 2, 4, 6, 8, 10 or 12 |
| layer-wise learning-rate decay | 0.50 to 1.00 |
| attention dropout | 0.05 to 0.30 |
| hidden dropout | 0.05 to 0.30 |

Three search methods get the same budget of real BERT trainings: random search (control), MO-PSO (particle swarm optimizing a weighted sum of validation F1 and trainable fraction) and NSGA-II (non-dominated sorting on the two objectives, so it returns a Pareto front).

## Experiments

| # | Task | Design | Result |
| --- | --- | --- | --- |
| A | IMDb | GA and DE tune PSO's own settings, with a baseline and an ablation (3 seeds) | No reliable gain from meta-tuning. Test F1: baseline 0.9116, default PSO 0.9147 at 65% of the parameters, GA-tuned 0.9138, random 0.9137. Without layer-wise LR decay training diverges. |
| B | IMDb | Multi-objective search, 5 seeds, 10 real trainings per method, non-inferiority margin 0.005 F1 | MO-PSO (39% of the parameters) and NSGA-II (26%) are statistically non-inferior to the baseline (0.9124); random search is not. |
| C | SST-5 | The Experiment B design on a harder 5-class task (macro-F1, margin 0.01) | The saving does not carry over. Baseline 0.5264; MO-PSO 0.5226 at 65% of the parameters, random 0.5119, NSGA-II 0.5008 at 26%. |
| D | SST-5 | 10% linear warm-up, 3x search budget (30 trainings per method), final model chosen by the Pareto rule | Conclusion unchanged. Baseline 0.5252; MO-PSO 0.5143 at 26%, random 0.5011, NSGA-II 0.5000 at 13.5%. None reaches non-inferiority. |

Every number comes from the runs in these notebooks (A and B from earlier versions of the same Kaggle notebook). Search never looks at the test split: model selection uses validation F1 and trainable fraction only, the margin and the objective weight were fixed before each run, and the words "better", "non-inferior" and "no reliable difference" are produced by the tests, not by hand.

## What is in this repository

- `experiment_C_sst5_multi_objective.ipynb` — Experiment C: data, search space, baseline, the three searches, final training with 5 seeds, statistics and figures.
- `experiment_D_sst5_warmup_pareto_selection.ipynb` — Experiment D: the same pipeline with warm-up, 30 trainings per method and the Pareto selection rule.
- `experiment_C_final_comparison.png`, `experiment_C_pareto_search.png` — Experiment C: test F1 and trainable parameters per method, and every configuration the searches evaluated with the Pareto fronts.
- `experiment_D_final_comparison.png`, `experiment_D_pareto_search.png` — the same two plots for Experiment D.

Experiments A and B ran on IMDb in earlier versions of the same Kaggle notebook; the pipeline is the one in these two notebooks with the IMDb dataset and, for A, a single objective. The notebooks are also public on Kaggle:

- https://www.kaggle.com/code/mahmoudtarek118/notebook11f9f01ab1
- https://www.kaggle.com/code/mahmoudtarek118/notebooka86788a8f5

## Figures

Experiment C, test F1 and trainable parameters per method:

![Experiment C comparison](experiment_C_final_comparison.png)

Experiment C, every configuration the searches evaluated (the line is each method's Pareto front):

![Experiment C Pareto fronts](experiment_C_pareto_search.png)

Experiment D, test F1 and trainable parameters per method:

![Experiment D comparison](experiment_D_final_comparison.png)

Experiment D, search cloud and Pareto fronts:

![Experiment D Pareto fronts](experiment_D_pareto_search.png)

## How to run

Each notebook is self-contained and runs top to bottom on one GPU.

- Environment: a Kaggle notebook with a T4 GPU and internet enabled, or any machine with `torch`, `transformers`, `datasets`, `scipy`, `pandas` and `matplotlib`.
- Data: SST-5 (`SetFit/sst5`) is downloaded from the Hugging Face hub by the first data cell.
- Cost: Experiment C took about 1.6 h and Experiment D about 2.6 h on one T4.
- Outputs: `all_seed_results.csv`, `comparison.csv`, `search_quality.csv`, `seed_replicates_partial.csv`, `results_bundle.json` and the two figures are written to the working directory. A `cache/` folder keeps one JSON per training run, so a crashed session can resume where it stopped.

The budget and seed constants sit in the first code cell if you want a shorter run.

## Limitations

- One search run per method, so differences between MO-PSO, NSGA-II and random search are descriptive; the experiments cannot show that one algorithm beats another.
- Two datasets (IMDb, SST-5) and one model (`bert-base-uncased`).
- Fewer trainable parameters saves optimizer state and memory during training. It does not make inference faster or the deployed model smaller.
