# Predict Student Dropout and Academic Success: a classification algorithms case study

## Definition

This is a data science project based on the *Predict Students' Dropout and Academic Success* dataset, available in the [UC Irvine Machine Learning Repository](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success).

The main goal is to compare the performance of four classification algorithms and establish metrics to find out which one performs best. Project developed for the *Data Science I* course (Faculty of Computing, Federal University of Uberlândia).

## Dataset

- **Source:** Polytechnic Institute of Portalegre (Portugal), collected from students of undergraduate courses.
- **Size:** 4,424 students and 36 predictor attributes, plus the target.
- **Predictors:** demographic (marital status, nationality, gender, age...), socioeconomic (parents' qualification and occupation, scholarship, debtor...), academic at enrollment (application mode, course, admission grade...), academic performance in the 1st and 2nd semesters (credited, enrolled, evaluated and approved curricular units, grades) and macroeconomic indicators (unemployment, inflation, GDP).
- **Target:** `Dropout`, `Enrolled` or `Graduate`.

| Class | Students | Share |
|---|---|---|
| Graduate | 2,209 | 49.9% |
| Dropout | 1,421 | 32.1% |
| Enrolled | 794 | 17.9% |

The classes are **imbalanced**, which shaped both the pre-processing and the choice of evaluation metrics.

> Realinho, V., Machado, J., Baptista, L., Martins, M.V. (2022). *Predicting Student Dropout and Academic Success*. Data, 7(11), 146.

## Algorithms

The four algorithms used were, in order:

1. Random Forest
2. KNN
3. Multinomial Logistic Regression
4. SVM

## Metrics

The main metrics used to evaluate each algorithm were:

1. **F1 macro** (unweighted mean of the F1 score of each class, so every class weighs the same)
2. Precision
3. Recall (per class)
4. Accuracy
5. Confusion matrices

F1 macro was the main metric: accuracy alone is misleading here, since always predicting `Graduate` would already be right about 50% of the time.

## Languages and libraries

Python, with `scikit-learn`, `pandas`, `numpy`, `matplotlib` and `joblib`.

## Branches and pre-processing

The project is divided into five branches. `main` contains the general pre-processing, and each of the other four branches contains everything from `main` plus the pre-processing and code specific to one algorithm: `[branch-rf]`, `[branch-knn]`, `[branch-lr]` and `[branch-svm]`.

**General pre-processing (`main`)**
- Duplicate removal.
- Hidden missing values (codes `99` and `90` in occupations, `34` in qualifications).
- Check for impossible values (out-of-range grades, non-binary values in binary attributes...).
- Attribute typing (nominal, ordinal, binary, discrete, continuous).
- Aggregation of categories (e.g. occupations 46 → 13 groups, application mode 18 → 7, nationality → 2).
- Stratified 80/20 train/test split, with the same seed for all algorithms.

**Algorithm-specific pre-processing**

| Algorithm | Specific steps |
|---|---|
| Random Forest | One-hot encoding of the nominal attributes; no scaling needed; `class_weight="balanced"` |
| KNN | `[one-hot encoding, z-score standardization]` |
| Multinomial Logistic Regression | One-hot encoding with a reference category dropped; parents' qualifications as ordinal values; z-score standardization; `class_weight="balanced"` |
| SVM | `[one-hot encoding, z-score standardization, class weights]` |

Every fitted transformation (encoding, scaling, imputation) is fitted **only on the training data**, inside a scikit-learn `Pipeline`, to avoid data leakage.

## Procedure

1. After the specific pre-processing, hyperparameters are tuned on the training set with `GridSearchCV`, using stratified `[5]`-fold cross-validation and F1 macro as the criterion.
2. Two hyperparameter configurations are evaluated for each algorithm: the **default** one (A) and the **best one found by the grid search** (B).
3. Each configuration is trained once on the whole training set and evaluated once on the held-out test set (20%), which the model never saw.
4. The final configuration of each algorithm is chosen by cross-validation F1 macro, never by test performance.
5. Each script prints the metrics, the confusion matrix and a comparison between the two configurations.

## Results

Best-of-grid configuration (B) of each algorithm:

| Algorithm | F1 macro (CV) | F1 macro (test) | Accuracy | Recall Dropout | Recall Enrolled | Recall Graduate |
|---|---|---|---|---|---|---|
| Random Forest | 0.7250 | 0.7046 | 0.7492 | 0.7007 | 0.5912 | 0.8371 |
| KNN | 0.6897 | 0.6919 | 0.7299 | 0.6408 | 0.6604 | 0.8122 |
| Logistic Regression | 0.7162 | 0.7002 | 0.7367 | 0.6831 | 0.6541 | 0.8009 |
| SVM | 0.7055 | 0.6826 | 0.7186 | 0.6655 | 0.6478 | 0.7783 |

Main findings:
- **Random Forest** had the best F1 macro and the best recall for `Dropout`, which is the most costly error in this problem. Its gap to Logistic Regression is smaller than the variation between folds.
- `Graduate` is the easiest class and `Enrolled` the hardest in every algorithm: it is an intermediate state that overlaps with the other two.
- Changing hyperparameters mattered a lot for KNN and SVM and little for Random Forest and Logistic Regression.
- Logistic Regression came close to Random Forest while being far easier to interpret.

Figures (F1 macro, recall per class, confusion matrices and configurations) are generated in `[figures/]`.

## Repository structure

```
[adjust to your actual layout]
├── dataset/                 # data.csv (not versioned)
├── pre-processing/
│   ├── geral/               # split, typing, general pre-processing
│   └── <algorithm>/         # encoding, balancing, hyperparameters (per branch)
├── <evaluation folder>/     # avaliacao_final.py
├── resultados/<algorithm>/  # comparacao_configuracoes.csv, predicoes_teste.csv
└── graficos/                # graficos_comparativos.py
```

## How to run

1. Clone the repository and install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `data.csv` from the [UCI page](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) and place it in `[dataset/]`.
3. On each algorithm branch, run in this order:
   ```bash
   python [balanceamento.py]        # class balancing check
   python [hiperparametros.py]      # grid search, saves melhores_hiperparametros.json
   python [avaliacao_final.py]      # final evaluation on the test set
   ```
4. Copy each algorithm's result files to `resultados/<algorithm>/` and, on `main`, run:
   ```bash
   python graficos/graficos_comparativos.py
   ```

## Limitations and future work

- The test set has only 885 students (159 `Enrolled`), so differences of about 0.02 in F1 macro should be read with caution.
- `Enrolled` remains the hardest class for all algorithms.
- Possible next steps: resampling (SMOTE), feature selection, boosting models (e.g. LightGBM) and analysis of feature importance.

## Authors

Nicolas Honorato Lima, Patrick Ramos Barbosa and Eduardo Souza Rocha.

## Disclaimer

Some AI tools such as Claude and Opencode were used in this project.
