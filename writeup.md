# Titanic Survival Classifier — Results & Limitations Write-Up

## Problem Definition
Predict whether a Titanic passenger survived (`survived`) from their passenger class (`pclass`), sex (`sex`), age (`age`), and ticket fare (`fare`); `survived` is the target variable, and the remaining four columns are the features.

## Data Preparation & Split
- Loaded the Titanic dataset via `seaborn.load_dataset("titanic")` (891 rows) and selected `survived`, `pclass`, `sex`, `age`, and `fare`.
- Dropped 177 rows with missing `age` values, leaving **714** complete records (overall survival rate: **40.6%**, 290/714).
- Encoded `sex` numerically as `1` for female and `0` for male.
- Split into training (**571** rows) and test (**143** rows) sets using `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`, preserving the 40.6% survival rate in both splits and ensuring reproducibility.

## Results Summary
- **Majority-Class Baseline:** Always predicting the most common outcome (`0` = did not survive) yields **0.594 (59.4%)** accuracy and **0.406** MSE on the test set.
- **Decision Tree (`max_depth=4`, `random_state=42`):**
  - **Test Accuracy:** **0.797 (79.7%)** — an improvement of **+20.3 percentage points** over the baseline (training accuracy: **0.848**).
  - **Test MSE:** **0.203** on binary 0/1 predictions (`1 - accuracy`), and **0.152** on predicted probabilities (Brier score).
  - **Confusion Matrix** (`[[72, 13], [16, 42]]`):
    - **True Negatives (72):** Passengers who did not survive and were correctly predicted as did not survive.
    - **False Positives (13):** Passengers who did not survive but were incorrectly predicted as survived.
    - **False Negatives (16):** Passengers who actually survived but were incorrectly predicted as did not survive.
    - **True Positives (42):** Passengers who actually survived and were correctly predicted as survived.
  - **Precision / Recall:** For `Survived (1)`, precision is **0.76** and recall is **0.72** (F1 = **0.74**); for `Did Not Survive (0)`, precision is **0.82** and recall is **0.85** (F1 = **0.83**).
- **Most Important Features (`model.feature_importances_`):**
  1. `sex`: **0.545**
  2. `pclass`: **0.235**
  3. `age`: **0.138**
  4. `fare`: **0.082**
- **Depth & Overfitting (`max_depth` 1 to 12):**
  - Test accuracy peaks at `max_depth=3` (**0.811**, MSE **0.189**) and remains strong at `max_depth=4` (**0.797**).
  - Beyond `max_depth=4`, training accuracy climbs from **0.848** up to **0.968** at `max_depth=12`, while test accuracy falls to **0.762–0.790** (**0.776** at depth 12). Very deep trees memorize noise and rare edge cases in the training sample, hurting generalization to unseen data.

## Limitations
1. **Small Dataset & Noisy Test Metrics:** With only 714 clean rows and 143 test samples, each single misclassified passenger shifts test accuracy by ~0.7 percentage points. A single 80/20 split therefore produces noisy estimates; k-fold cross-validation would provide a more reliable measure.
2. **Discarded Missing Ages:** Dropping all 177 rows with missing `age` removes nearly 20% of the passengers, which reduces training data and can introduce selection bias if missingness was correlated with passenger class or survival.
3. **Excluded Features & Single-Tree Fragility:** Useful signals such as family size (`sibsp`, `parch`), embarkation port, and passenger title were excluded. Additionally, a single Decision Tree makes rigid axis-aligned splits and is sensitive to small changes in the training data (ensemble methods like Random Forests are more stable).
4. **Historical Specificity:** The patterns learned reflect 1912 maritime evacuation norms ("women and children first" and class-based deck access) and do not generalize beyond this historical event.
