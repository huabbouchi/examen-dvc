# ⛏️ Industrial Mineral Flotation Prediction

**Industrial AI · Machine Learning · MLOps · Reproducible Pipelines**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-Version%20Control-945DD6?logo=dvc&logoColor=white)
![DagsHub](https://img.shields.io/badge/DagsHub-Remote%20Storage-155DA8)

> From industrial process data to a reproducible Machine Learning pipeline: predicting silica concentration in mineral flotation while versioning datasets, models and evaluation results.

## 📌 Project at a glance

| | Project summary |
| :--- | :--- |
| 🏭 **Domain** | Mining and mineral processing |
| 🎯 **Task** | Supervised regression — silica concentration prediction |
| 📊 **Dataset** | 1,817 observations · 8 numerical input features |
| 🧠 **Model** | Gradient Boosting Regressor |
| ⚙️ **Workflow** | 5 automated DVC stages |
| 📈 **Test R²** | 0.2212 — baseline with limited predictive performance |
| 🔁 **Reproducibility** | Git, DVC, DagsHub and versioned configuration |

## 1. 🏭 Industrial context

Mineral flotation is a separation process widely used in the mining industry to separate valuable minerals from unwanted material. In iron ore processing, the silica content of the final concentrate is an important quality indicator.

Air flow, flotation cell levels, reagent flow rates and pulp properties can all be associated with the quality of the resulting concentrate. Machine Learning offers a way to model these relationships from historical operating data.

This project explores how a data-driven regression model could support process engineers while demonstrating a reproducible MLOps workflow.

Potential industrial applications include quality prediction, process monitoring, reduction of production variability and decision support. These are prospective applications, not validated operational capabilities of the current model.

## 2. 📊 Dataset

The dataset includes 1,817 observations, eight numerical explanatory variables, a timestamp and the target variable. The timestamp is excluded from the current model.

| Feature | Description |
| :--- | :--- |
| `ave_flot_air_flow` | Average flotation air flow |
| `ave_flot_level` | Average flotation cell level |
| `iron_feed` | Iron ore feed |
| `starch_flow` | Starch reagent flow |
| `amina_flow` | Amine collector flow |
| `ore_pulp_flow` | Ore pulp flow |
| `ore_pulp_pH` | Ore pulp pH |
| `ore_pulp_density` | Ore pulp density |
| **`silica_concentrate`** | **Target: silica concentration in the final concentrate** |

**Data source:** [DataScientest — raw.csv](https://datascientest-mlops.s3.eu-west-1.amazonaws.com/mlops_dvc_fr/raw.csv)

## 3. 🧠 Machine Learning methodology

The regression model is implemented with Scikit-learn's `GradientBoostingRegressor`. Gradient boosting combines successive decision trees to improve predictions by learning from previous errors.

| Step | Method | Purpose |
| :--- | :--- | :--- |
| 01 · Split | 80% training / 20% test | Separate model development from final evaluation |
| 02 · Normalize | `StandardScaler` | Standardize numerical inputs |
| 03 · Optimize | `GridSearchCV`, 3-fold CV | Select hyperparameters using training data |
| 04 · Train | Gradient Boosting | Fit and serialize the final model |
| 05 · Evaluate | MSE, RMSE, MAE, R² | Quantify predictive performance on the test set |

The scaler is fitted only on the training set and applied to the test set. Standardization is included as an explicit preprocessing stage for this workflow; tree-based gradient boosting does not normally require it.

The grid search explores eight combinations (24 cross-validation fits, excluding refitting):

| Hyperparameter | Candidate values |
| :--- | :--- |
| `n_estimators` | 100, 200 |
| `learning_rate` | 0.01, 0.1 |
| `max_depth` | 3, 5 |

Hyperparameter selection uses negative mean squared error. The configuration is centralized in [`params.yaml`](params.yaml), with a fixed random seed of 42 for reproducibility.

## 4. ⚙️ Automated MLOps pipeline

The five Python scripts are orchestrated by DVC. Each stage declares its inputs, outputs and execution command, allowing DVC to reproduce the workflow and rerun affected stages when dependencies change.

```mermaid
flowchart TD
    RAW[Raw dataset] --> SPLIT[01 · Data split]
    SPLIT --> NORM[02 · Normalization]
    SPLIT -->|y train| GRID[03 · Grid search]
    NORM -->|X train scaled| GRID
    GRID -->|Best parameters| TRAIN[04 · Model training]
    NORM -->|X train scaled| TRAIN
    SPLIT -->|y train| TRAIN
    TRAIN -->|Trained model| EVAL[05 · Evaluation]
    NORM -->|X test scaled| EVAL
    SPLIT -->|y test| EVAL
    EVAL --> PRED[Predictions · CSV]
    EVAL --> MET[Metrics · JSON]
    classDef data fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e;
    classDef stage fill:#ede9fe,stroke:#7c3aed,color:#4c1d95;
    classDef result fill:#dcfce7,stroke:#16a34a,color:#14532d;
    class RAW data;
    class SPLIT,NORM,GRID,TRAIN,EVAL stage;
    class PRED,MET result;
```

### Why DVC and DagsHub?

| Component | Responsibility |
| :--- | :--- |
| **Git / GitHub** | Source code, configuration, metrics and DVC metadata |
| **DVC** | Versioning of datasets and models, dependency tracking and pipeline execution |
| **DagsHub** | Remote DVC storage, project collaboration and pipeline visualization |
| **`dvc.yaml`** | Pipeline stages and their dependencies and outputs |
| **`dvc.lock`** | Recorded state and file hashes of the executed pipeline |

This separation keeps datasets and serialized models outside the Git history while retaining the metadata needed to retrieve them and reproduce the workflow.

## 5. 📈 Model performance

The final model was evaluated on the held-out test set (20% of the original dataset).

| Metric | Test result | Desired direction |
| :--- | ---: | :---: |
| Mean Squared Error (MSE) | 0.7795 | ↓ |
| Root Mean Squared Error (RMSE) | 0.8829 | ↓ |
| Mean Absolute Error (MAE) | 0.6925 | ↓ |
| Coefficient of Determination (R²) | **0.2212** | ↑ |

```text
R² · Explained variance on the test set
[████░░░░░░░░░░░░░░░░] 22.1%
```

The model explains approximately 22.1% of the variance in the target on this test set, indicating limited predictive performance. The MAE is approximately 0.69 in the original target units.

The result should be treated as an initial baseline rather than a production-ready solution. The main contribution of this project is the implementation of an automated, version-controlled and reproducible industrial ML workflow.

The evaluation stage automatically produces [`metrics/scores.json`](metrics/scores.json) and `data/prediction.csv` (actual and predicted values).

## 6. 📁 Project structure

```text
examen-dvc/
├── .dvc/                         # DVC configuration
├── data/
│   ├── raw_data/
│   │   ├── raw.csv                # DVC-managed input
│   │   └── raw.csv.dvc            # Git-tracked metadata
│   ├── processed_data/           # Split and standardized datasets
│   └── prediction.csv            # Actual and predicted values
├── metrics/
│   └── scores.json               # Evaluation metrics
├── models/
│   ├── best_params.pkl            # Selected hyperparameters
│   └── gbr_model.pkl              # Trained regression model
├── src/
│   ├── data/
│   │   ├── data_split.py
│   │   └── normalize.py
│   └── models/
│       ├── grid_search.py
│       ├── training.py
│       └── evaluate.py
├── .dvcignore
├── .gitignore
├── dvc.yaml                      # Pipeline definition
├── dvc.lock                      # Pipeline state
├── params.yaml                   # Model and split configuration
├── requirements.txt              # Python dependencies
└── README.md
```

The tree represents the local project after retrieving or generating DVC-managed files. Some data and model files are stored remotely rather than directly in GitHub.

## 7. 🚀 Getting started

### Install dependencies

After cloning this repository, open a terminal at its root. The following commands are intended for Linux (Ubuntu) and Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Retrieve data and model artifacts

```bash
dvc pull
```

The DagsHub remote is defined in `.dvc/config`. Access to the remote and authentication may be required. If needed, configure your own DagsHub credentials locally rather than committing them to Git:

```bash
dvc remote modify dagshub --local auth basic
dvc remote modify dagshub --local user YOUR_DAGSHUB_USERNAME
dvc remote modify dagshub --local ask_password true
```

Use your personal access token when prompted for a password. Never commit tokens or `.dvc/config.local`.

### Reproduce the workflow

```bash
dvc repro
```

DVC executes the required stages according to their dependencies. To force a full rerun, use `dvc repro --force`.

### Explore the pipeline and results

```bash
dvc dag
dvc metrics show
```

The pipeline and the recorded execution state are available in [`dvc.yaml`](dvc.yaml) and [`dvc.lock`](dvc.lock).

## 8. 🔬 Limitations and future improvements

The current approach uses a random train/test split. Industrial process measurements can exhibit temporal dependence, so chronological validation is needed to assess generalization to future operating conditions. In addition, the scaler is fitted before cross-validation in the present workflow; a fold-specific preprocessing pipeline would provide stricter validation. The scaler is not serialized separately, which also limits standalone inference on new raw data.

| Priority | Improvement |
| :--- | :--- |
| 🔴 High | Exploratory data analysis, temporal validation and comparison with simple baseline models |
| 🔴 High | Feature engineering: lagged measurements, rolling statistics and process dynamics |
| 🟠 Medium | Compare alternative regressors and extend hyperparameter optimization |
| 🟠 Medium | Integrate preprocessing into a Scikit-learn pipeline, persist it and analyze feature importance (e.g. SHAP) |
| 🟢 Long term | REST API deployment, monitoring and industrial validation |

The current model identifies statistical relationships; it does not establish causal effects or demonstrate that changing a process parameter will improve concentrate quality.

## 9. 🛠️ Technology stack

`Python` · `Pandas` · `Scikit-learn` · `PyYAML` · `Pickle` · `JSON` · `Git` · `GitHub` · `DVC` · `DagsHub` · `VS Code` · `Ubuntu`

## 10. 👤 Author & acknowledgements

**Houssein Abbouchi**  
PhD in Mechanics · AI Engineer · Data Scientist  
Focus: Industrial AI, Machine Learning and MLOps

Developed as a practical MLOps project using the [DataScientest DVC examination template](https://github.com/DataScientest-Studio/examen-dvc) and the associated mineral flotation dataset. The project is intended for educational and portfolio purposes.

---

**Industrial AI is not only about training models — it is also about making experiments reproducible, traceable and maintainable.**
