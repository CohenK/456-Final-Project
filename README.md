# Bank Customer Churn Prediction

Predicting which bank customers will leave, and comparing 10 classification models, from a majority-class baseline to XGBoost, on how well they actually find churners.

**CECS 456 (Machine Learning), CSULB, Fall 2026**

> **Status:** in progress. A neural network comparison, decision-threshold tuning, class-weight tuning and a `ZeroBalance` feature are being added.

## Why this problem

Losing customers is costly for banks. If a model can flag the customers most likely to leave, the bank can focus retention efforts on them. This project evaluates **how well** different models predict churn on this dataset. It doesn't claim to explain **why** customers leave.

## Dataset

Kaggle's public [Churn Modelling dataset](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling):

| Property | Value |
|---|---|
| Rows × columns | 10,000 × 14 |
| Predictors used | 10 (credit score, geography, gender, age, tenure, balance, number of products, credit card, active member, salary) |
| Dropped | `RowNumber`, `CustomerId`, `Surname` (identifiers with no predictive meaning) |
| Target | `Exited` (1 = left, 0 = stayed) |
| Class balance | 2,037 churners (20.4%) vs. 7,963 non-churners (79.6%) |

The class imbalance is the central challenge. A model can look accurate while missing most of the customers who actually leave.

## Why churners matter more than stayers

The two kinds of mistakes a churn model can make don't cost the bank the same amount.

| Mistake | What happens | Cost to the bank |
|---|---|---|
| **False negative:** a churner predicted as "stayed" | No one reaches out, and the customer leaves | Lost deposits, fees and future revenue from that customer, plus the cost of winning a new customer to replace them |
| **False positive:** a stayer predicted as "churn" | The bank contacts a customer who wasn't going to leave | The cost of a retention call, email or offer |

A missed churner is usually the more expensive error, because it's a permanent loss, while a false alarm costs one retention contact. Acquiring a new customer typically costs more than keeping an existing one, so each missed churner also has a replacement cost.

The purpose of the model is to find the customers who are about to leave. Correctly predicting that a stayer will stay doesn't lead the bank to do anything differently, but correctly flagging a churner gives it a chance to keep that customer. A model's value therefore comes from how many churners it catches, which is why this project focuses on **churn recall, precision and F1** rather than overall accuracy.

The class imbalance makes this worse. Because only 20.4% of customers churn, a model that ignores them entirely still scores 79.7% accuracy (the baseline) while being useless to the bank. Without weighting churners up, models are pulled toward the same behavior.

Favoring churners has limits. Every false alarm costs money and can annoy customers, so a model that flags almost everyone isn't useful either. The right balance depends on the real ratio of the two costs, which a bank would know and this dataset doesn't. That's why precision is reported alongside recall, and why the final choice of model and threshold is framed as a business decision (see Key findings).

## Approach

- **Split:** stratified 80/20 train/test split (`random_state=42`). The test set was never used for model selection.
- **Preprocessing:** one-hot encoding for `Geography` and `Gender`, and standard scaling fit on the training set only.
- **Imbalance:** `class_weight="balanced"` for every model except the baseline. XGBoost uses `scale_pos_weight` (about 3.9) instead. See [Handling class imbalance](#handling-class-imbalance) below.
- **Tuning:** `GridSearchCV` with 5-fold cross-validation, scored on churn F1.
- **Metrics:** churn recall, precision and F1, ROC AUC, and the confusion matrix. Accuracy is reported but never relied on alone.

**Models:** majority-class baseline, logistic regression, decision tree (unpruned, pre-pruned, post-pruned), random forest (default and tuned), bagging, AdaBoost and XGBoost. A neural network (MLP) is in progress.

### Handling class imbalance

Only about 1 in 5 customers churns, so an unweighted model can score well by mostly predicting "stayed". The baseline shows the extreme case: 79.7% accuracy with zero churners caught.

**What `class_weight="balanced"` does.** It makes training mistakes on the rarer class cost more. Each class gets the weight `n_samples / (n_classes × n_samples_in_class)`:

| Class | Count | Weight |
|---|---|---|
| Churners (`Exited = 1`) | 2,037 | 10,000 / (2 × 2,037) ≈ **2.45** |
| Stayers (`Exited = 0`) | 7,963 | 10,000 / (2 × 7,963) ≈ **0.63** |

A missed churner therefore costs about **3.9×** as much as a false alarm on a stayer. This matches the `scale_pos_weight ≈ 3.9` (stayers ÷ churners) given to XGBoost, which has no `class_weight` parameter. Because the split is stratified, the training-set weights are essentially the same. No rows are added or removed; only the training penalty changes. For bagging, the weight is set on the base decision trees, since `BaggingClassifier` doesn't take `class_weight` itself.

**Effect on the results.** Weighting shifts the recall–precision tradeoff toward recall: the model finds more churners but also flags more customers who would have stayed. Logistic regression (0.70 recall, 0.39 precision) shows this clearly. Weighting mostly moves where the model draws the line between "churn" and "stay"; it doesn't make the model better at ranking customers by risk, so ROC AUC is expected to change little.

**Why favor churners.** Missing a churner is the costly error (see [Why churners matter more than stayers](#why-churners-matter-more-than-stayers)). `"balanced"` is a reasonable default, not necessarily the best weight. Other `class_weight` options considered:

| Setting | What it does |
|---|---|
| `None` (default) | Every row counts equally; the model leans toward the majority class |
| `"balanced"` | Weights set automatically from class sizes (used here) |
| Custom dict, e.g. `{0: 1, 1: 3}` | Sets the penalty directly, e.g. from the real cost of losing a customer vs. a retention call |
| `"balanced_subsample"` | Random forest / extra trees only; recomputes the weights on each tree's bootstrap sample |

## Results

Test set: 2,000 customers, 407 of them churners.

| Model | Test accuracy | Churn recall | Churn precision | Churn F1 | ROC AUC |
|---|---|---|---|---|---|
| Baseline (always "stayed") | 0.797 | 0.00 | 0.00 | 0.00 | — |
| Logistic regression | 0.714 | 0.70 | 0.39 | 0.50 | 0.777 |
| Decision tree (unpruned) | 0.772 | 0.46 | 0.44 | 0.45 | 0.655 |
| Decision tree (pre-pruned, `max_depth=6`) | 0.759 | 0.77 | 0.45 | 0.56 | 0.833 |
| Decision tree (post-pruned, `ccp_alpha≈0.0011`) | 0.761 | **0.78** | 0.45 | 0.57 | 0.852 |
| Random forest (default) | **0.860** | 0.44 | **0.78** | 0.56 | 0.851 |
| Random forest (tuned) | 0.845 | 0.64 | 0.61 | 0.62 | **0.864** |
| Bagging | 0.850 | 0.62 | 0.63 | **0.63** | 0.851 |
| AdaBoost | 0.784 | 0.72 | 0.48 | 0.58 | 0.838 |
| XGBoost | 0.816 | 0.69 | 0.54 | 0.60 | 0.849 |
| Neural network (MLP) | _in progress_ | | | | |

## Key findings

1. **Accuracy is misleading here.** The baseline scores 79.7% accuracy while catching zero churners. The default random forest has the best accuracy (86.0%) but finds only 44% of churners.
2. **The unpruned tree overfits badly.** It scores 100% training accuracy but 77.2% on test data, with 46% churn recall. Cross-validated pruning raised churn recall to 78% and cut the train–test gap from 0.228 to 0.010.
3. **Ensembles give the best balance.** Bagging has the best churn F1 (0.63) and the tuned random forest the best ROC AUC (0.864).
4. **The top models are statistically close.** The ROC AUCs of the top six models fall within about 0.03 of each other, a gap that could come from random variation in a 2,000-customer test set. No single model is a clear winner.
5. **Model choice depends on the business cost.** If missing a churner is expensive, the post-pruned tree (78% recall) may be preferable. If retention outreach is expensive, the tuned forest or bagging gives fewer false alarms.

## Limitations and next steps

- The dataset was assembled for teaching and may not reflect real customer behavior, so conclusions apply to this dataset only.
- Every model uses the default 0.5 decision threshold. Tuning the threshold with cross-validation is the clearest next step. Class weights and the threshold move the same recall–precision tradeoff, so the threshold will be tuned with the weights held fixed, checking precision as well as recall to avoid flagging nearly everyone.
- `"balanced"` was used without comparing alternatives. Adding `class_weight` to the `GridSearchCV` grid (for example `[None, "balanced", {0: 1, 1: 2}, {0: 1, 1: 3}, {0: 1, 1: 5}]`, scored on churn F1) would let cross-validation choose the weight, and `"balanced_subsample"` is worth trying on the tuned random forest.
- **Planned feature: `ZeroBalance`.** A large share of customers have a balance of exactly 0. A binary flag (`df["ZeroBalance"] = (df["Balance"] == 0).astype(int)`, added before the split) would let models treat "no money in the account" as its own group rather than the low end of a continuous value. The churn rate per group will be checked first (`df.groupby("ZeroBalance")["Exited"].mean()`).
- Results come from a single train/test split. Repeated or nested cross-validation would give confidence intervals for the comparisons.

## Run it

```bash
pip install pandas numpy scikit-learn xgboost matplotlib jupyter
jupyter notebook churn.ipynb
```

Note: `Churn_Modelling.xls` is a CSV file despite its extension, and the notebook reads it with `pd.read_csv`.

## Files

| File | Contents |
|---|---|
| `churn.ipynb` | Full pipeline: data checks, preprocessing, all models, ROC plot and comparison |
| `Churn_Modelling.xls` | Dataset (CSV format) |
