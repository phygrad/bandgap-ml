# Predicting experimental band gaps from chemical formulas

How well can a model predict a measured band gap from the formula alone, and does it still work on chemistry it has not seen?

![Cross-validation error and predicted against measured gaps](results/results.png)

## Results

Mean absolute error in eV, five-fold cross-validation, 4,604 compounds:

| Model | Random split | Split by chemical system |
| --- | --- | --- |
| Predict the median | 0.976 | 0.976 |
| Ridge regression | 0.718 | 0.721 |
| Random forest | 0.436 | 0.452 |
| XGBoost | **0.388** | **0.402** |

- **The model generalises.** In the second split, every compound made of the same elements stays in one fold, so no test system appears in training. The error rises by only about 4%.
- **Finding metals is easier than sizing gaps.** 53% of the compounds have zero gap. Used as a score for "has a gap", the XGBoost prediction reaches an AUC of 0.92.

## Method

Each formula becomes 146 features: Magpie element statistics, stoichiometry and valence-orbital occupation, computed with matminer. Predictions are kept inside the range of the training data. Hyperparameters were set once and not tuned, so there is no tuning leakage and probably some room to improve.

## Run it

```bash
pip install -r requirements.txt
python src/evaluate.py
```

The script downloads the data, checks its checksum, and writes `results/`. It takes a few minutes on four cores.

## Limits

A formula does not fix a structure, so polymorphs with different gaps look identical to the model. Splitting by chemical system still leaves similar systems, such as Ga-As and Ga-P, on both sides.

## Data

The `matbench_expt_gap` set, from Y. Zhuo, A. Mansouri Tehrani and J. Brgoch, *J. Phys. Chem. Lett.* **9**, 1668 (2018), as curated for Matbench by A. Dunn et al., *npj Comput. Mater.* **6**, 138 (2020). Downloaded from the copy in the MIT-licensed CrabNet repository.
