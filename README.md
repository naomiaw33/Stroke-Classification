# Stroke Classification Using Machine Learning

AI SCI 290A - Project 2 | UC Irvine | Fall 2026

**Presentation video:** [Watch the project presentation on YouTube](https://www.youtube.com/watch?v=1t6dvqdZooM)

## Project Overview

This project compares machine learning models of different complexity for classifying recorded stroke status in an imbalanced dataset. The main research question is whether random forest and small neural networks improve classification performance compared with logistic regression. Additional analyses examine feature reduction, the predictive contribution of age, neural network architecture and consistency across random seeds, and classification errors across age groups.

## Dataset

The [Stroke Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) contains 5,110 observations, including 249 with a recorded stroke (4.87%). The target variable is `stroke` (0 = no stroke, 1 = stroke). After removing the observation ID, 10 predictors remain, including age, average glucose level, BMI, hypertension, and heart disease. BMI contains 201 missing values.

**Dataset reliability:** During the final evaluation stage, I became aware of a 2026 study that identified serious concerns regarding the provenance and reliability of this dataset, including insufficient documentation and irregularities in the data. Its authenticity could not be verified. Therefore, this project is intended solely as an educational comparison of machine learning methods. The results should not be interpreted as reliable clinical findings or used to estimate future stroke risk.

Source: [Evidence of unreliable data and poor data provenance in clinical prediction model research and clinical practice (2026), BMC Medicine](https://doi.org/10.1186/s12916-026-04981-y).

## Methodology

* **Data preparation:** Stratified 60/20/20 training, validation, and test split (random seed 290). Median imputation, one-hot encoding, and numerical scaling were applied where appropriate using preprocessing pipelines fitted on training data only. Validation and test observations use the stored training-set transformations without refitting.
* **Feature selection:** Compared all 10 predictors, a reduced set of five predictors (age, average glucose level, BMI, hypertension, and heart disease), and the reduced set without age.
* **Models:** Majority-class baseline, L2-regularized logistic regression, random forest with restricted tree depth, and small L2-regularized neural networks with hidden layers `(8,)`, `(16,)`, and `(16, 8)`. Each neural network architecture was trained with three random seeds (290, 42, and 123).
* **Class imbalance and evaluation:** Balanced class weights (logistic regression and random forest) or sample weights (neural networks) increased the influence of minority-class observations during training. Average precision (AP) was the primary model selection metric because it summarizes precision across levels of recall without relying on a single threshold. Recall alone does not account for false positives. The other evaluated metrics were precision, recall, F1-score, ROC-AUC, and accuracy. The selected model was evaluated on the held-out test set using its default classification threshold, followed by age-group and misclassification analyses.

## Results

### Validation performance

|Model|Precision|Recall|F1-score|Average precision|
|-|-:|-:|-:|-:|
|Majority-class baseline|0.0000|0.00|0.0000|0.0489|
|Logistic regression (full)|0.1294|0.74|0.2202|0.1479|
|Logistic regression (reduced)|0.1272|0.72|0.2162|0.1536|
|Logistic regression (without age)|0.1129|0.56|0.1879|0.1002|
|Random forest (reduced)|0.1311|0.64|0.2177|0.1532|
|Selected neural network (reduced)|0.1286|0.72|0.2182|**0.1669**|

### Final test performance

The selected neural network has two hidden layers `(16, 8)` and random seed 290.

|Accuracy|Precision|Recall|F1-score|ROC-AUC|Average precision|
|-:|-:|-:|-:|-:|-:|
|0.7466|0.1281|0.7200|0.2175|0.8405|0.1629|

### Key findings

* Reducing the feature set maintained comparable performance, while removing age substantially reduced average precision.
* Random forest and logistic regression achieved comparable validation performance. The selected neural network achieved the highest validation AP, but neural networks did not consistently outperform logistic regression across random initializations.
* The final model identified 36 of 50 positive test observations but produced 245 false positives. Its low precision remains a major limitation.
* The model tended to miss positive observations among younger age groups and incorrectly classify negative observations among older age groups.

Overall, increasing model complexity did not necessarily improve classification performance under the evaluated conditions.

## Limitations and Future Directions

In addition to the dataset reliability concerns, limitations include severe class imbalance, limited predictors, potential information leakage from exploratory analysis conducted before splitting the dataset, limited hyperparameter exploration, and the use of a single data split without cross-validation or external validation. Multiple neural network seeds assess training randomness, not variability across data splits. Predicted probabilities were not calibrated, and the timing of predictor measurements relative to stroke is unknown.

Future work should prioritize a dataset with verifiable provenance, training-only feature selection, additional validation, and comparisons of alternative class imbalance strategies and model configurations.

## Repository Structure

|File or directory|Description|
|-|-|
|`01_data_exploration.ipynb`|Exploratory data analysis and feature selection rationale|
|`02_data_preprocessing.ipynb`|Data splitting and preprocessing configurations|
|`03_model_training.ipynb`|Model training, comparison, and selection|
|`04_model_evaluation.ipynb`|Test evaluation, error analysis, and conclusions|
|`scripts/`|Standalone Python versions of the four computational stages|
|`main.py`|Single entry point for the complete experiment|
|`requirements.txt`|Required Python package versions|
|`figures/`|Generated visualizations|
|`data/`|Original dataset and generated processed files (not tracked)|

## Reproducing the Experiment

1. Download the original CSV from the [dataset page](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) and place it at `data/healthcare-dataset-stroke-data.csv` in the repository. Create the `data/` directory if necessary.
2. Activate a Python environment and install the required packages from the repository root:

```bash
   python -m pip install -r requirements.txt
   ```

3. Run the complete experiment from the repository root:

```bash
   python main.py
   ```

The command executes data exploration, preprocessing, model training, and model evaluation in sequence. It prints the results and generates 31 figures in `figures/` and 11 processed data and model files in `data/processed/`. Existing generated files with the same names will be overwritten. No prior notebook execution is required.

The complete workflow was tested in a clean project copy and reproduced the reported final test metrics. Minor numerical differences may occur across software environments or operating systems.

