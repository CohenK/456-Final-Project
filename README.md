# Bank Customer Churn Prediction

Predicting which bank customers will leave, and comparing 19 classification model configurations, from a majority-class baseline to XGBoost and neural networks, on how well they actually find churners.

**CECS 456 (Machine Learning), CSULB, Fall 2026**

> **Status:** final project submission. 

## AI use disclosure

Claude was used for parts of this assignment:

- **Applying course material:** cross referencing earlier homework assignments from this course to help apply those methods to this project.
- **Checking outputs:** double checking whether the model outputs and results looked correct.
- **Debugging:** helping debug the code in the notebook.
- **Formatting graphs:** helping format the graphs in the notebook.
- **Formatting this README:** organizing and formatting the write up, since there was a lot of data to transfer from the notebook into it.
- **Choosing and implementing an improvement:** Claude was consulted on which model improvement technique would be most effective, recommended decision threshold tuning, and provided the suggested implementation used in the Decision Threshold Tuning section of the notebook. We reviewed the method and results.
- **Reviewing the report:** used Claude to review the report and resolve any inconsistencies. Based on that review, the AI suggested extra implementations (scaling inside cross-validation pipelines, validation-based neural network selection with multiple seeds, the ZeroBalance ablation, cost-based evaluation, and bootstrap confidence intervals), which we implemented with the guidance of AI. We reviewed the methods and results.
- **Report:** drafting and editing the final report from the notebook results and the project check-in.

## Why this problem

Losing customers is costly for banks. If a model can flag the customers most likely to leave, the bank can focus retention efforts on them. This project evaluates **how well** different models predict churn on this dataset. It doesn't claim to explain **why** customers leave.

## Dataset

Kaggle's public [Churn Modelling dataset](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling):

| Property | Value |
|---|---|
| Rows × columns | 10,000 × 14 |
| Predictors used | 10 (credit score, geography, gender, age, tenure, balance, number of products, credit card, active member, salary), plus 1 engineered feature (`ZeroBalance`) |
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

- **Split:** stratified 80/20 train/test split (`random_state=42`). The test set was not used to tune any tree or ensemble model. The three original neural network architectures were compared on it by hand, so a fourth network was chosen only on a validation split of the training data (see Approach and [Limitations](#limitations-and-next-steps)).
- **EDA and data checks:** run on all 10,000 rows (including the future test set) for description only: feature distributions, churn rate by feature, an IQR outlier check (outliers kept, since the 4-product and very low credit score outliers all churned), and duplicate and valid-range checks (no problems found).
- **Preprocessing:** one-hot encoding for `Geography` and `Gender`, a `ZeroBalance` flag (balance of exactly 0), and standard scaling fit on the training set only. For the tuned logistic regression, Naive Bayes and SVM, the scaler sits inside a `Pipeline`, so in each CV fold it is fit on that fold's training part only.
- **Imbalance:** `class_weight="balanced"` for most models, and `class_weight={0: 1, 1: 3}` for one random forest. XGBoost uses `scale_pos_weight` (about 3.9) instead, and the neural networks use `pos_weight` with the same ratio. Tuned Naive Bayes uses 50/50 class priors instead. See [Handling class imbalance](#handling-class-imbalance) below.
- **Tuning:** `GridSearchCV` with 5-fold cross-validation, scored on churn F1, for every model except the baseline and the neural networks. The neural networks use early stopping on a validation split taken from the training set. A validation-selected network is chosen from 12 candidates (3 shapes × learning rate 0.01/0.003 × weight decay 0/0.0001) on a validation split of the training data only, then refit with 5 seeds to measure seed variation.
- **Metrics:** churn recall, precision and F1, ROC AUC, and the confusion matrix. Accuracy is reported but never relied on alone.
- **Decision threshold:** each model's cutoff is also tuned on out-of-fold training predictions (5-fold) to maximize churn F1, and compared with the default 0.5 on the test set.
- **Cost-based evaluation:** each model's expected cost per customer at assumed missed-churner : false-alarm cost ratios of 3:1, 5:1 and 10:1, with the cutoff for each ratio chosen on out-of-fold training predictions.
- **Uncertainty:** paired bootstrap 95% confidence intervals (1,000 resamples of the test set) for ROC AUC, tuned-cutoff churn F1, and each model's AUC gap to XGBoost.
- **Ablation:** every model refit without `ZeroBalance` to measure what the engineered feature adds.

**Models:** majority-class baseline, logistic regression (default, and tuned with L1/L2 regularization), Naive Bayes (default and tuned), SVM (tuned), decision tree (unpruned, pre-pruned, post-pruned), random forest (default, tuned, and tuned with a 1:3 class weight), bagging, AdaBoost, XGBoost, and four PyTorch neural networks (MLPs) trained with stochastic gradient descent: base, deep, tapered, and one selected on validation data.

### Handling class imbalance

Only about 1 in 5 customers churns, so an unweighted model can score well by mostly predicting "stayed". The baseline shows the extreme case: 79.7% accuracy with zero churners caught.

**What `class_weight="balanced"` does.** It makes training mistakes on the rarer class cost more. Each class gets the weight `n_samples / (n_classes × n_samples_in_class)`:

| Class | Count | Weight |
|---|---|---|
| Churners (`Exited = 1`) | 2,037 | 10,000 / (2 × 2,037) ≈ **2.45** |
| Stayers (`Exited = 0`) | 7,963 | 10,000 / (2 × 7,963) ≈ **0.63** |

A missed churner therefore costs about **3.9×** as much as a false alarm on a stayer. This matches the `scale_pos_weight ≈ 3.9` (stayers ÷ churners) given to XGBoost, which has no `class_weight` parameter, and the `pos_weight` in the neural networks' loss. Because the split is stratified, the training-set weights are essentially the same. No rows are added or removed; only the training penalty changes. For bagging, the weight is set on the base decision trees, since `BaggingClassifier` doesn't take `class_weight` itself.

**Effect on the results.** Weighting shifts the precision/recall tradeoff toward recall: the model finds more churners but also flags more customers who would have stayed. Logistic regression (0.71 recall, 0.39 precision) shows this clearly. Weighting mostly moves where the model draws the line between "churn" and "stay"; it doesn't make the model better at ranking customers by risk, so ROC AUC is expected to change little. The two tuned random forests show this: the 1:3 weight and `"balanced"` (about 1:3.9) have nearly the same ROC AUC (0.867 vs. 0.866), but the lighter 1:3 weight trades recall (0.65 vs. 0.70) for precision (0.60 vs. 0.58). Grid search picked slightly different depths and tree counts for the two, so the weight isn't the only difference between them.

**Why favor churners.** Missing a churner is the costly error (see [Why churners matter more than stayers](#why-churners-matter-more-than-stayers)). `"balanced"` is a reasonable default, not necessarily the best weight. Other `class_weight` options considered:

| Setting | What it does |
|---|---|
| `None` (default) | Every row counts equally; the model leans toward the majority class |
| `"balanced"` | Weights set automatically from class sizes (used for most models) |
| Custom dict, e.g. `{0: 1, 1: 3}` | Sets the penalty directly, e.g. from the real cost of losing a customer vs. a retention call (used for one random forest) |
| `"balanced_subsample"` | Random forest / extra trees only; recomputes the weights on each tree's bootstrap sample |

## Results

Test set: 2,000 customers, 407 of them churners.

| Model | Test accuracy | Churn recall | Churn precision | Churn F1 | ROC AUC |
|---|---|---|---|---|---|
| Baseline (always "stayed") | 0.797 | 0.00 | 0.00 | 0.00 | 0.500 |
| Logistic regression | 0.715 | 0.71 | 0.39 | 0.50 | 0.777 |
| Logistic regression (tuned, L1, `C=0.01`) | 0.707 | 0.74 | 0.39 | 0.51 | 0.780 |
| Naive Bayes (default) | 0.810 | 0.39 | 0.54 | 0.45 | 0.757 |
| Naive Bayes (tuned, 50/50 priors) | 0.700 | 0.63 | 0.36 | 0.46 | 0.757 |
| SVM (RBF kernel, `C=1`) | 0.792 | 0.75 | 0.49 | 0.59 | 0.852 |
| Decision tree (unpruned) | 0.777 | 0.46 | 0.45 | 0.46 | 0.659 |
| Decision tree (pre-pruned, `max_depth=6`) | 0.758 | 0.77 | 0.45 | 0.56 | 0.831 |
| Decision tree (post-pruned, `ccp_alpha≈0.0011`) | 0.761 | 0.78 | 0.45 | 0.57 | 0.852 |
| Random forest (default) | **0.863** | 0.44 | **0.80** | 0.57 | 0.855 |
| Random forest (tuned) | 0.837 | 0.70 | 0.58 | **0.64** | 0.866 |
| Random forest (tuned, class weight 1:3) | 0.841 | 0.65 | 0.60 | 0.62 | 0.867 |
| Bagging | 0.833 | 0.68 | 0.58 | 0.62 | 0.853 |
| AdaBoost | 0.784 | 0.72 | 0.48 | 0.58 | 0.838 |
| XGBoost | 0.798 | 0.76 | 0.50 | 0.60 | **0.871** |
| Neural network, base (3 × 12) | 0.789 | 0.77 | 0.49 | 0.60 | 0.863 |
| Neural network, deep (5 × 12) | 0.782 | 0.76 | 0.48 | 0.59 | 0.863 |
| Neural network, tapered (12-8-4) | 0.764 | **0.80** | 0.45 | 0.58 | 0.860 |
| Neural network, validation-selected (3 × 12, lr 0.003, weight decay 0.0001) | 0.767 | 0.78 | 0.46 | 0.58 | 0.863 |

All values are at the default 0.5 cutoff and come from one complete run of the notebook. Neural network values can shift by about 0.01 on a different computer. The base, deep and tapered networks were compared on the test set, so their scores are slightly optimistic; the validation-selected network's score is the fair one (over 5 seeds: ROC AUC 0.858 ± 0.002, churn F1 0.577 ± 0.016).

## Key findings

1. **Accuracy is misleading here.** The baseline scores 79.7% accuracy while catching zero churners. The default random forest has the highest accuracy of any model (86.3%) but finds only 44% of churners, compared with 70% for the tuned forest (83.7% accuracy).
2. **The unpruned tree overfits badly.** It scores 100% training accuracy but 77.7% on test data, with 46% churn recall. Cross-validated pruning raised churn recall to 78% and cut the generalization error from 0.223 to 0.010.
3. **Ensembles give the best balance.** The tuned random forest has the best churn F1 at the default cutoff (0.64), and XGBoost has the best ROC AUC (0.871), just ahead of the two tuned forests (0.866 to 0.867).
4. **Neural networks didn't beat the trees.** The three networks reach ROC AUC 0.860 to 0.863, just below the tuned forests and XGBoost, and their best churn F1 (0.60) is below the tuned forest (0.64). Removing one feature (`ZeroBalance`) reverses the order of the three hand-picked networks, and 5 seeds of one configuration move churn F1 by ±0.016, so the differences between the architectures look like noise. On validation data the simplest shape (base, 3 × 12) ranked first and the deep network last.
5. **Nonlinear models beat linear ones.** The trees, ensembles, RBF SVM (ROC AUC 0.852), and neural networks all beat logistic regression (0.780 tuned) and Naive Bayes (0.757). Churn depends on the features in nonlinear ways: customers with 2 products churn at 7.6%, but those with 1 churn at 27.7% and those with 3 or 4 at 83% to 100%, a pattern a straight-line model can't represent.
6. **What drives churn in this data.** Age and number of products matter most (shuffling either drops the weighted forest's ROC AUC by about 0.11 to 0.12), followed by activity, being in Germany, and balance. Credit score, salary, tenure, and credit card ownership barely matter, and L1 regularization set the last three (plus Spain) to exactly 0 in logistic regression. These are the features the models rely on, not proof of why customers leave.
7. **Zero-balance customers churn less, but flagging them doesn't help the models.** 36% of customers have a balance of exactly 0, and they churn at 13.8% vs. 24.1% for everyone else. An ablation that refits every model without the `ZeroBalance` flag changes ROC AUC by 0.004 or less for every model and churn F1 by 0.010 or less for every non-neural model, and shuffling it changes the weighted forest's AUC by only 0.007, since a tree can already split `Balance` at 0.
8. **The top models are statistically close.** The ROC AUCs of the top ten models (from the SVM and post-pruned tree at 0.852 to XGBoost at 0.871) fall within about 0.019 of each other, a gap that could come from random variation in a 2,000-customer test set. Bootstrap intervals confirm it: XGBoost's AUC lead over the two tuned forests includes 0 (−0.002 to +0.009 and −0.002 to +0.012), while its lead over bagging, the SVM, the pruned trees and AdaBoost excludes 0. Each model's AUC is only known to about ±0.02 and its F1 to about ±0.04. The data supports tiers, not a single winner.
9. **Speed isn't the deciding factor.** Every model trains in about 5 seconds or less and scores 2,000 customers in under a quarter of a second. Naive Bayes and logistic regression are fastest, the neural networks are slowest to train (2.8 to 5.0 s), and the SVM is slowest to predict (212 ms). XGBoost has the best ROC AUC and is also one of the fastest models.
10. **Model choice depends on the business cost.** If missing a churner is expensive, the tapered network (80% recall) or the post-pruned tree (78%) may be preferable, at the cost of more false alarms (precision 0.45). If retention outreach is expensive, a higher-precision model such as the weighted random forest (0.60) gives fewer false alarms.
11. **Tuning the decision cutoff fixes lopsided operating points.** Each model's cutoff was chosen from 5-fold out-of-fold predictions on the training set to maximize churn F1, then applied once to the test set. Churn F1 rose most for the post-pruned tree (0.570 to 0.631), the deep network (0.588 to 0.644), the default random forest (0.565 to 0.610), and XGBoost (0.604 to 0.634). Over-flagging models moved their cutoff up (0.62 to 0.69) and the under-flagging default forest moved it down (0.32). The already balanced tuned forests and bagging changed by 0.009 or less, and logistic regression stayed at about 0.50. Eight models now sit between 0.616 and 0.644 churn F1, so tuning the cutoff confirms that no single model is a clear winner.
12. **At realistic cost ratios, XGBoost and the tuned forests are cheapest.** With the cutoff chosen for each cost ratio, XGBoost has the lowest expected cost at 3:1 (0.278 per customer) and 5:1 (0.385), and the 1:3-weighted forest at 10:1 (0.527), against 0.796 for contacting everyone and 0.611 to 2.035 for contacting no one. As the cost of a missed churner rises, XGBoost's best cutoff falls and its recall rises from 0.71 to 0.91.

## Limitations and next steps

- The dataset was assembled for teaching and may not reflect real customer behavior, so conclusions apply to this dataset only.
- The results table above uses the default 0.5 decision threshold. The cross-validated cutoffs (finding 11) maximize churn F1, and the cost-based cutoffs (finding 12) use assumed cost ratios; a bank should use its real ratio.
- Only two class weights have been compared (`"balanced"` and `{0: 1, 1: 3}`, on the random forest). Adding `class_weight` to the `GridSearchCV` grid (for example `[None, "balanced", "balanced_subsample", {0: 1, 1: 2}, {0: 1, 1: 3}, {0: 1, 1: 5}]`, scored on churn F1) would let cross-validation choose the weight.
- The three original neural network architectures were compared on the test set, so their scores are slightly optimistic. The validation-selected network addresses this, but its search was small (12 candidates) and used a single validation split.
- Results come from a single train/test split. The bootstrap intervals capture test-set sampling variation but not variation from re-splitting or retraining; repeated or nested cross-validation would capture both.
- The exploratory analysis looked at all 10,000 rows, including the future test set. It was used only for description and to motivate `ZeroBalance`, which the ablation shows has no measurable effect.
- Results depend on package versions. Running the same code with different scikit-learn and XGBoost versions changed several selected hyperparameters and results, and one scikit-learn version silently ignored the `l1_ratio` setting the logistic regression grid originally used (the grid now uses `penalty`). Neural network results also shift by about 0.01 between computers. `requirements.txt` pins the versions used for the committed outputs.

## Run it

```bash
pip install -r requirements.txt   # Python 3.10
jupyter notebook FinalProject.ipynb
```

Note: `Churn_Modelling.xls` is a CSV file despite its extension, and the notebook reads it with `pd.read_csv`.

## Files

| File | Contents |
|---|---|
| `FinalProject.ipynb` | Full pipeline: data checks, preprocessing, all models, ROC plots, threshold tuning, ablation, cost evaluation, bootstrap intervals and comparison |
| `Churn_Modelling.xls` | Dataset (CSV format) |
| `requirements.txt` | Pinned package versions used for the committed outputs |
