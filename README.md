# Medical Insurance Cost Prediction

## 1. Problem Statement & Stakeholders
* **Real-World Problem:** Health insurance providers and actuarial planners face financial risk when annual healthcare expenditures per beneficiary vary widely due to demographic and lifestyle factors such as smoking and obesity.
* **Prediction Question & Target Column:** Can we accurately predict an individual's annual billed medical insurance cost based on demographic and health indicators? The continuous target column is **`charges`** (annual medical costs in USD).
* **Beneficiaries & Decision Supported:** Health insurance underwriters and actuarial analysts use these predictions to estimate expected claim costs, structure fair policy pricing, and manage financial reserves.

---

## 2. Data Source & Preparation
* **Data Source:** Publicly available *Medical Cost Personal Datasets* (`insurance.csv`, originally from Brett Lantz's *Machine Learning with R* repository and mirrored on Kaggle), containing **1,338 beneficiary records** and **7 columns** (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`).
* **Data Inspection & Quality Checks:**
  * Verified dimensions (`1,338 rows x 7 columns`), data types (`int64`, `float64`, `object`), and summary statistics (`charges` mean = `$13,270.42`, median = `$9,382.03`, range = `$1,121.87` to `$63,770.43`).
  * Checked missing values (`0` missing across all columns) and domain-impossible values (`0` negative ages, `0` non-positive BMIs, `0` negative children counts, and `0` non-positive charges).
  * Identified `1` exact duplicate row and retained it as a valid independent beneficiary profile.
* **Leak-Free Splitting & Preprocessing:**
  * Split the dataset into **80% training (`1,070` samples)** and **20% unseen test (`268` samples)** (`random_state=42`) **before** any preprocessing.
  * Applied `StandardScaler` to numeric features (`age`, `bmi`, `children`) and `OneHotEncoder(drop='first')` to categorical features (`sex`, `smoker`, `region`) inside a `Pipeline` fitted strictly within each training fold to prevent data leakage.

---

## 3. Methodology & Test Set Results
Four regression models were evaluated on the training set using **5-Fold Cross-Validation** optimizing for **MAE** (Mean Absolute Error, chosen because it measures average error directly in US dollars without being overly distorted by extreme medical outliers):
* **Gradient Boosting:** `$2,609.07` (+/- `$238.87`) — **Selected Model (Lowest Validation MAE)**
* **Random Forest:** `$2,809.49` (+/- `$153.29`)
* **Linear Regression:** `$4,234.98` (+/- `$248.01`)
* **Ridge Regression:** `$4,246.63` (+/- `$247.09`)

### Final Evaluation on Unseen Test Set (268 Samples)
| Model | MAE ($) | RMSE ($) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Baseline (Mean Predictor)** | $9,593.34 | $12,465.61 | -0.00 |
| **Gradient Boosting (Selected)** | **$2,443.48** | **$4,329.57** | **0.88** |

* **Key Comparison:** **Gradient Boosting** reduces Mean Absolute Error by **74.53%** compared to the Mean Baseline (`$2,443.48` vs `$9,593.34`) and explains **88%** of the variance ($R^2 = 0.88$) on unseen test data.

### Honest Error Analysis (Test Set Residuals)
* **Total Test Beneficiaries:** `268`
* **Median Absolute Error:** `$1,493.26`
* **High-Accuracy Predictions:** `68.28%` of test predictions fall within `$2,000` of actual billed medical charges.
* **Large Residual Cases (`> $10,000` error):** `17` cases (maximum single error: `$21,525.59`).
* **Interpretation:** Prediction errors are lowest for routine, non-smoking beneficiary profiles. Large errors occur primarily when patients experience sudden, high-cost medical emergencies or chronic conditions not captured by basic demographic features.

---

## 4. Limitations & Human-in-the-Loop Decision Authority
* **Model Limitations:** The dataset includes only 7 basic attributes and lacks clinical history, pre-existing conditions, prescription records, and genetic factors, which limits accuracy on sudden high-cost medical events. Additionally, the sample size (1,338 records) reflects a specific U.S. cohort and requires recalibration for other populations or current healthcare inflation.
* **Human-in-the-Loop:** This model is strictly an **analytical decision-support tool**. **All final underwriting approvals, policy pricing adjustments, and coverage decisions remain entirely in the hands of human actuaries and insurance underwriters**, who must comply with healthcare regulations and review individual policy contexts.

---

## 5. How to Run & Obtain Data
1. **Requirements:** Python 3.8+ with `pandas`, `numpy`, `matplotlib`, and `scikit-learn`.
2. **Dataset:** The dataset (`insurance.csv`, 1,338 rows) is included in this repository and is automatically fetched by the notebook from the public *Machine Learning with R* dataset repository (`stedy/Machine-Learning-with-R-datasets`).
3. **Execution:** Open `Medical_Insurance_Cost_Prediction.ipynb` in Google Colab or Jupyter Notebook and select **Runtime > Run all** to reproduce all data checks, cross-validation results, test metrics, and diagnostic plots.