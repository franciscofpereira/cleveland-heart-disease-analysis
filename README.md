# Heart Disease: Machine Learning Project

Coursework for **02452 Machine Learning** at the Technical University of Denmark (DTU). The project has two parts, each with a written report and a Jupyter notebook. Both parts work on the **UCI Heart Disease (Cleveland)** dataset: first exploring it, then building and statistically comparing regression and classification models.

---

## Abstract

The dataset has 303 patient records described by 13 clinical attributes (age, sex, chest-pain type, resting blood pressure, cholesterol, maximum heart rate, ST depression and others) plus a binary label for the presence of heart disease.

- **Part 1: Data exploration and visualisation.** Clean the data, detect outliers, look at distributions and correlations, and use **Principal Component Analysis (PCA)** to see how the data is structured and whether the two classes separate.
- **Part 2: Supervised learning.**
  - **Regression:** predict a patient's *maximum heart rate achieved* (`thalach`) from the other attributes. We compare a **regularised linear (Ridge) regression**, a **one-hidden-layer artificial neural network (PyTorch)** and a mean-predicting baseline, using **two-level (nested) 10×10 cross-validation** and **paired t-tests**.
  - **Classification:** predict whether a patient has heart disease (`target`). We compare **L2-regularised logistic regression**, a **decision tree** and a majority-class baseline, using nested 10×10 cross-validation and the **correlated t-test** for cross-validation (Setup II).

### Key results

| Task | Model | Mean outer-fold test error |
|---|---|---|
| Regression (MSE, bpm²) | Ridge regression | **≈ 347** |
| | ANN (best h ∈ {2, 5}) | ≈ 372 |
| | Baseline (mean) | ≈ 529 |
| Classification (error rate) | Logistic regression | **≈ 18.4 %** |
| | Decision tree (best depth 2–5) | ≈ 22.8 % |
| | Baseline (majority class) | ≈ 46.0 % |

- Both learned models clearly beat the baseline in each task (p < 0.001).
- For regression, the linear model did significantly better than the ANN (p ≈ 0.04).
- For classification, the gap between logistic regression and the decision tree was **not** statistically significant (p ≈ 0.18).
- In the final logistic-regression model, the most influential features are the number of major vessels (`ca`), `sex`, chest-pain type, `oldpeak` and exercise-induced angina (`exang`).

---

## Repository structure

```
Machine-Learning-Project/
├── README.md
├── .vscode/
│   └── settings.json                       # Editor settings (Live Server port)
│
├── report1/                                # Part 1: data exploration & PCA
│   ├── Machine_Learning_Report_Group31.pdf # Written report for Part 1
│   ├── Project1-Code.ipynb                 # Notebook: cleaning, outliers, distributions,
│   │                                       #   correlation heatmap, PCA
│   └── heart.csv                           # Heart disease dataset (303 rows)
│
└── report2/                                # Part 2: regression & classification
    ├── Machine_Learning_Report_2.pdf       # Written report for Part 2
    ├── project2.ipynb                      # Notebook with all Part 2 experiments
    ├── heart.csv                           # Same dataset (copy, UTF-8 with BOM)
    ├── output.txt                          # Full log of the nested CV for the ANN vs.
    │                                       #   Ridge regression experiment
    ├── classification_results.csv          # Per-fold results of the classification
    │                                       #   nested CV (best depth / λ and test errors)
    ├── classification_coefficients.csv     # Coefficients of the final logistic
    │                                       #   regression model, ranked by magnitude
    └── classification_feature_importance.png  # Bar plot of those coefficients
```

### Contents of `report2/project2.ipynb`

| Section | What it does |
|---|---|
| **Regression Part A** | One-hot encodes `cp`, `restecg` and `slope`, then sweeps the Ridge penalty λ (log-spaced 10⁻¹ to 10⁴) with 10-fold CV, standardising inside each fold. Reports the train/test error and R² of the unregularised model, the regularised model and the baseline, then interprets the coefficients of the final model. |
| **Regression Part B** | Nested 10×10 cross-validation that tunes the ANN's hidden units h ∈ {1, 2, 5, 10, 50} and Ridge's λ, then compares both with the baseline. The log goes to `output.txt`. Paired t-tests follow (CV Setup I). |
| **Classification** | Nested 10×10 cross-validation that tunes logistic regression's λ (10⁻⁴ to 10⁴) and the decision tree's `max_depth`, then compares both with the majority-class baseline. Includes the correlated t-test (Setup II, ρ = 1/K), interpretation of the final model, and the feature-importance plot. |

---

## Dataset

`heart.csv` is the widely used 303-row version of the Cleveland Heart Disease dataset (UCI Machine Learning Repository).

| Column | Description |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest-pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) |
| `restecg` | Resting ECG result (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment (0–2) |
| `ca` | Number of major vessels coloured by fluoroscopy (0–3) |
| `thal` | Thalassemia (dropped during preprocessing) |
| `target` | 1 = heart disease, 0 = no heart disease |

**Preprocessing used in both parts:** the `thal` column is dropped, and rows with an invalid `ca` value (anything outside 0–3) are removed.

---

## Getting started

### Prerequisites

- Python **3.11 or newer** (the notebooks were run on 3.11 and 3.12)
- Jupyter (Notebook or Lab) or VS Code with the Jupyter extension

### Installation

```bash
git clone https://github.com/<your-username>/Machine-Learning-Project.git
cd Machine-Learning-Project

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install numpy pandas matplotlib seaborn scipy scikit-learn torch jupyter
```

### Running the notebooks

The notebooks load `heart.csv` with a relative path, so start Jupyter **from inside the matching report folder** (or open the notebook there in VS Code):

```bash
# Part 1: exploration & PCA
cd report1
jupyter notebook Project1-Code.ipynb

# Part 2: regression & classification
cd ../report2
jupyter notebook project2.ipynb
```

Then choose **Run All**. Things to know:

- In Part 2, the **Regression Part B** cell trains 10 × 10 × 5 neural networks for 1000 epochs each. It can take a while on a CPU. Its output goes to `output.txt` and does not appear in the notebook.
- Running the classification section overwrites `classification_results.csv` and `classification_feature_importance.png`.
- Each section of `project2.ipynb` reloads the data, so you can run the three sections independently. Run the cells inside a section in order.

---

## Reports

The full methodology, figures and discussion are in the PDF reports:

- [`report1/Machine_Learning_Report_Group31.pdf`](report1/Machine_Learning_Report_Group31.pdf): Part 1, data exploration and PCA
- [`report2/Machine_Learning_Report_2.pdf`](report2/Machine_Learning_Report_2.pdf): Part 2, regression, classification and model comparison
