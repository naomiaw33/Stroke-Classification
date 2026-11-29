"""Train and compare stroke classification models using training and validation data."""

# Data handling and visualization
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib  # Load preprocessing configurations from Notebook 2 and save fitted model pipelines
from pathlib import Path

# Preprocessing
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone

# Classification models
from sklearn.dummy import DummyClassifier  # Majority-class baseline
from sklearn.linear_model import LogisticRegression  # Models A1, A2, and A3
from sklearn.ensemble import RandomForestClassifier  # Model B
from sklearn.neural_network import MLPClassifier  # Models C1, C2, and C3

# Evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,  # harmonic mean of precision and recall
    roc_auc_score,  # ability to distinguish between classes across classification thresholds
    average_precision_score,  # precision-recall performance across thresholds
    confusion_matrix,
    ConfusionMatrixDisplay
)
# Class imbalance
from sklearn.utils.class_weight import compute_class_weight
import sklearn

# Define project-relative paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
FIGURES_DIR = PROJECT_DIR / "figures"


# Function for saving a figure
def save_figure(filename):
    """Save and close the current figure."""
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


# Function to calculate model evaluation metrics
def evaluate_model(model, X, y):
    # Generate class predictions and predicted probabilities
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    # Calculate evaluation metrics
    results = {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1-score": f1_score(y, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, y_prob),
        "Average Precision": average_precision_score(y, y_prob)
    }

    return results

# Define a function to display a confusion matrix
def plot_confusion_matrix(model, X, y, model_name, filename):
    y_pred = model.predict(X)

    cm = confusion_matrix(y, y_pred, labels=[0, 1])

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Stroke", "Stroke"]
    )

    disp.plot(cmap="Blues")
    plt.title(f"{model_name} - Confusion Matrix")
    save_figure(filename)


def main():
    # Check the inputs created by data_preprocessing.py
    required_files = [
        "X_train.csv", "y_train.csv", "X_val.csv", "y_val.csv",
        "scaled_preprocessor.joblib", "rf_preprocessor.joblib"
    ]
    for filename in required_files:
        if not (DATA_DIR / filename).is_file():
            raise FileNotFoundError(
                f"Missing input: {DATA_DIR / filename}. Run data_preprocessing.py first."
            )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


    print("\n2. Load training and validation data")

    # Define the directory containing the saved data splits
    data_dir = DATA_DIR

    # Load training set
    X_train = pd.read_csv(data_dir / "X_train.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze("columns")  # converts a single-column DataFrame into a pandas Series

    # Load validation set
    X_val = pd.read_csv(data_dir / "X_val.csv")
    y_val = pd.read_csv(data_dir / "y_val.csv").squeeze("columns")  # converts a single-column DataFrame into a pandas Series

    # Check the dimensions of the loaded datasets
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    print("\nX_val shape:", X_val.shape)
    print("y_val shape:", y_val.shape)

    # Verify that features and targets have matching lengths
    # If condition not satisfied, Python raises an error
    for name, X, y in [("Training", X_train, y_train), ("Validation", X_val, y_val)]:
        if len(X) != len(y) or y.ndim != 1:
            raise ValueError(f"{name} features and labels have incompatible shapes.")
        if y.isna().any() or set(y) != {0, 1}:
            raise ValueError(f"{name} labels must contain both binary classes without missing values.")
    if not X_train.columns.equals(X_val.columns):
        raise ValueError("Training and validation feature columns do not match.")

    # Verify the class proportions in the loaded datasets
    for name, target in [("Training", y_train),
                         ("Validation", y_val)]:
        print(f"\n{name} set class proportions (%):")
        print((target.value_counts(normalize=True).sort_index() * 100).round(2))  # Relative percentages of each class (Stroke or No Stroke)

    # Load the preprocessing configurations saved in Notebook 2
    scaled_preprocessor = joblib.load(data_dir / "scaled_preprocessor.joblib")  # for logistic regression and the neural network
    rf_preprocessor = joblib.load(data_dir / "rf_preprocessor.joblib")  # for random forest

    # Inspect the loaded preprocessing configurations
    print("Scaled preprocessing configuration:")
    print(scaled_preprocessor)

    print("\nRandom forest preprocessing configuration:")
    print(rf_preprocessor)

    print("\n3. Feature selection")

    # Create a copy of the training data for feature analysis
    train_df = X_train.copy()
    train_df["stroke"] = y_train

    print(train_df.head())

    # Calculate correlations between numerical and binary features and stroke
    stroke_correlations = train_df.corr(numeric_only=True)["stroke"]  # Calculate correlation coefficients b/w numerical and binary features with Stroke target variable

    print(stroke_correlations.drop("stroke").sort_values(ascending=False))

    # Define age groups for exploratory analysis
    age_bins = [0, 20, 40, 60, 80, float("inf")]
    age_labels = ["0-19", "20-39", "40-59", "60-79", "80+"]

    train_df["age_group"] = pd.cut(  # Assign each observation to an age group
        train_df["age"],
        bins=age_bins,
        labels=age_labels,
        right=False  # includes the lower boundary and excludes the upper boundary
    )

    # Calculate recorded stroke rates by age group
    age_stroke_rates = train_df.groupby(
        "age_group",
        observed=True  # includes only age groups that appear in the training data
    )["stroke"].agg(["count", "sum", "mean"])

    age_stroke_rates.columns = ["Total Cases", "Stroke Cases", "Stroke Rate (%)"]
    age_stroke_rates["Stroke Rate (%)"] *= 100

    print(age_stroke_rates.round(2))

    # Calculate recorded stroke rates by hypertension and heart disease status
    for feature in ["hypertension", "heart_disease"]:
        print(f"\nStroke rates by {feature}:")

        stroke_rates = train_df.groupby(feature)["stroke"].agg(
            ["count", "sum", "mean"]
        )

        stroke_rates.columns = ["Total Cases", "Stroke Cases", "Stroke Rate (%)"]
        stroke_rates["Stroke Rate (%)"] *= 100

        print(stroke_rates.round(2))

    # Examine stroke rates across categorical features
    categorical_features = [
        "gender",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status"
    ]

    for feature in categorical_features:
        print(f"\nStroke rates by {feature}:")

        stroke_rates = train_df.groupby(feature)["stroke"].agg(
            ["count", "sum", "mean"]
        )

        stroke_rates.columns = ["Total Cases", "Stroke Cases", "Stroke Rate (%)"]
        stroke_rates["Stroke Rate (%)"] *= 100

        print(stroke_rates.round(2))

    # Full feature set (10 predictors)
    full_features = X_train.columns.tolist()

    # Reduced feature set (5 predictors)
    reduced_features = [
        "age",
        "avg_glucose_level",
        "bmi",
        "hypertension",
        "heart_disease"
    ]

    # Reduced feature set without age (4 predictors)
    # the only difference between the two reduced feature sets is the removal of age, even if I modify the original reduced feature list later and rerun the cell
    reduced_no_age_features = [
        feature for feature in reduced_features if feature != "age"
    ]

    # Display the defined feature sets
    for name, features in [
        ("Full", full_features),
        ("Reduced", reduced_features),
        ("Reduced without age", reduced_no_age_features)
    ]:
        print(f"\n{name} feature set ({len(features)} features):")
        print(features)

    # Numerical features in the reduced feature set
    reduced_numerical_features = [
        "age",
        "avg_glucose_level",
        "bmi"
    ]

    # Numerical features in the reduced feature set without age
    reduced_no_age_numerical_features = [
        feature for feature in reduced_numerical_features if feature != "age"
    ]

    # Binary features shared by both reduced feature sets
    binary_features = ["hypertension", "heart_disease"]

    # Extract numerical preprocessing pipelines from Notebook 2
    scaled_numerical_pipeline = scaled_preprocessor.transformers[0][1]
    rf_numerical_pipeline = rf_preprocessor.transformers[0][1]

    # Full feature set preprocessing for Model A1
    full_scaled_preprocessor = clone(scaled_preprocessor)

    # Reduced feature set preprocessing for Models A2, C1, C2, and C3
    reduced_scaled_preprocessor = ColumnTransformer([
        ("numerical", clone(scaled_numerical_pipeline),
         reduced_numerical_features),
        ("binary", "passthrough", binary_features)
    ])

    # Reduced feature set without age preprocessing for Model A3
    reduced_no_age_preprocessor = ColumnTransformer([
        ("numerical", clone(scaled_numerical_pipeline),
         reduced_no_age_numerical_features),
        ("binary", "passthrough", binary_features)
    ])

    # Reduced feature set preprocessing for Model B
    reduced_rf_preprocessor = ColumnTransformer([
        ("numerical", clone(rf_numerical_pipeline),
         reduced_numerical_features),
        ("binary", "passthrough", binary_features)
    ])

    # Verify the feature-specific preprocessing configurations
    for name, configuration in [
        ("Full, scaled", full_scaled_preprocessor),
        ("Reduced, scaled", reduced_scaled_preprocessor),
        ("Reduced without age, scaled", reduced_no_age_preprocessor),
        ("Reduced, unscaled", reduced_rf_preprocessor)
    ]:
        print(f"\n{name}:")
        print(configuration)

    print("\n4. Evaluation strategy and class weights")

    # Calculate balanced class weights using the training set
    classes = y_train.sort_values().unique()  # Identify the unique classes

    weights = compute_class_weight(  # Calculate balanced class weights
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = dict(zip(classes, weights))  # Store the weights in a dictionary

    # Display class weights
    for label, weight in class_weights.items():
        print(f"Class {label}: {weight:.4f}")

    # Check installed version of sklearn
    print(sklearn.__version__)

    # Assign a weight to each training observation (Since version 1.7+)
    sample_weights = y_train.map(class_weights)

    print(sample_weights.head())

    print("\n5. Baseline model")

    # Initialize the majority-class classifier (predict most frequent target class: No Stroke)
    baseline_model = DummyClassifier(strategy="most_frequent")

    # Fit the baseline model using the training set
    baseline_model.fit(X_train, y_train)

    # Inspect the classes and their training proportions
    for label, proportion in zip(
        baseline_model.classes_,  # class labels
        baseline_model.class_prior_  # proportion of training observations belonging to each class
    ):
        print(f"Class {label}: {proportion:.2%}")

    # Evaluate the baseline model using the validation set
    baseline_results = evaluate_model(
        baseline_model,
        X_val,
        y_val
    )

    # Display evaluation metrics
    print(pd.Series(baseline_results).round(4))

    # Display the baseline confusion matrix
    plot_confusion_matrix(
        baseline_model,
        X_val,
        y_val,
        "Baseline Model",
        "validation_baseline_confusion_matrix.png"
    )

    print("\n6. Logistic regression")

    # Construct the full-feature logistic regression pipeline
    model_a1 = Pipeline([
        ("preprocessor", clone(full_scaled_preprocessor)),  # preprocess the data
        ("classifier", LogisticRegression(
            penalty="l2",  # L2 regularization
            C=1.0,  # control regularization strength
            class_weight=class_weights,  # Applies the balanced class weights calculated before
            max_iter=1000,
            random_state=290
        ))
    ])

    # Train Model A1
    model_a1.fit(X_train[full_features], y_train)

    # Evaluate Model A1 using the validation set
    a1_results = evaluate_model(
        model_a1,
        X_val[full_features],
        y_val
    )

    # Display evaluation metrics
    print(pd.Series(a1_results).round(4))

    # Display the Model A1 confusion matrix
    plot_confusion_matrix(
        model_a1,
        X_val[full_features],
        y_val,
        "Model A1 - Full Feature Set",
        "validation_model_a1_confusion_matrix.png"
    )

    # Construct the reduced-feature logistic regression pipeline
    model_a2 = Pipeline([
        ("preprocessor", clone(reduced_scaled_preprocessor)),  # preprocess the data
        ("classifier", LogisticRegression(
            penalty="l2",  # L2 regularization
            C=1.0,  # control regularization strength
            class_weight=class_weights,  # Applies the balanced class weights calculated before
            max_iter=1000,
            random_state=290
        ))
    ])

    # Train Model A2
    model_a2.fit(X_train[reduced_features], y_train)

    # Evaluate Model A2 using the validation set
    a2_results = evaluate_model(
        model_a2,
        X_val[reduced_features],
        y_val
    )

    # Display evaluation metrics
    print(pd.Series(a2_results).round(4))

    # Display the Model A2 confusion matrix
    plot_confusion_matrix(
        model_a2,
        X_val[reduced_features],
        y_val,
        "Model A2 - Reduced Feature Set",
        "validation_model_a2_confusion_matrix.png"
    )

    # Construct the reduced-feature logistic regression pipeline without age
    model_a3 = Pipeline([
        ("preprocessor", clone(reduced_no_age_preprocessor)),  # preprocess the data
        ("classifier", LogisticRegression(
            penalty="l2",  # L2 regularization
            C=1.0,  # control regularization strength
            class_weight=class_weights,  # Applies the balanced class weights calculated before
            max_iter=1000,
            random_state=290
        ))
    ])

    # Train Model A3
    model_a3.fit(X_train[reduced_no_age_features], y_train)

    # Evaluate Model A3 using the validation set
    a3_results = evaluate_model(
        model_a3,
        X_val[reduced_no_age_features],
        y_val
    )

    # Display evaluation metrics
    print(pd.Series(a3_results).round(4))

    # Display the Model A3 confusion matrix
    plot_confusion_matrix(
        model_a3,
        X_val[reduced_no_age_features],
        y_val,
        "Model A3 - Reduced Feature Set Without Age",
        "validation_model_a3_confusion_matrix.png"
    )

    # Compare validation performance across logistic regression models
    lr_comparison = pd.DataFrame({
        "Baseline": baseline_results,
        "Model A1": a1_results,
        "Model A2": a2_results,
        "Model A3": a3_results
    }).T

    print(lr_comparison.round(4))

    # Compare selected evaluation metrics
    comparison_metrics = [
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "Average Precision"
    ]

    # Make bar plot comparing performance metrics of different Logistic Regression models
    lr_comparison[comparison_metrics].plot(
        kind="bar",
        figsize=(10, 5),
        width=0.8
    )

    # Formatting
    plt.title("Logistic Regression Model Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.tight_layout()

    # Save figure
    save_figure("logistic_regression_comparison.png")

    print("\n7. Random forest")

    # Construct the random forest pipeline
    model_b = Pipeline([
        ("preprocessor", clone(reduced_rf_preprocessor)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,  # 100 decision trees
            max_depth=5,  # max depth of each tree
            min_samples_leaf=5,  # require at least 5 training observations in each leaf node
            class_weight=class_weights,
            random_state=290
        ))
    ])

    # Train Model B
    model_b.fit(X_train[reduced_features], y_train)

    # Inspect the depths of the trained decision trees
    tree_depths = [
        tree.get_depth()
        for tree in model_b.named_steps["classifier"].estimators_  # access individual trained decision trees
    ]

    print("Number of trees:", len(tree_depths))
    print("Minimum tree depth:", min(tree_depths))
    print("Maximum tree depth:", max(tree_depths))

    # Evaluate Model B on the validation set
    b_results = evaluate_model(
        model_b, X_val[reduced_features], y_val
    )

    print(pd.Series(b_results).round(4))

    # Display the confusion matrix for Model B
    plot_confusion_matrix(
        model_b, X_val[reduced_features], y_val,
        "Model B - Random Forest",
        "validation_model_b_confusion_matrix.png"
    )

    print("\n8. Neural networks")

    # Define neural network architectures
    architectures = {
        "C1": (8,),
        "C2": (16,),
        "C3": (16, 8)
    }

    # Random seeds for repeated training
    random_seeds = [290, 42, 123]

    # Shared hyperparameters for all neural network architectures
    mlp_params = {
        "activation": "relu",  # Hidden layers can learn nonlinear relationships
        "solver": "adam",  # Updates weights
        "alpha": 0.001,  # For L2 regularization. Stronger value to help limit overfitting.
        "learning_rate_init": 0.001,
        "max_iter": 1000
    }

    # Summarize neural network configurations
    for model_name, layers in architectures.items():
        print(f"Model {model_name}: {layers}")

    print("\nRandom seeds:", random_seeds)
    print("Total training runs:", len(architectures) * len(random_seeds))

    # Store trained neural networks and validation results
    mlp_models = {}  # 9 fitted model pipelines
    mlp_results = []  # validation metrics for each training run

    # Train each architecture using 3 random seeds
    for model_name, layers in architectures.items():  # 3 NN architectures
        for seed in random_seeds:  # 3 random seeds

            model = Pipeline([  # Constructs the neural network pipeline
                ("preprocessor", clone(reduced_scaled_preprocessor)),
                ("classifier", MLPClassifier(
                    hidden_layer_sizes=layers,
                    random_state=seed,
                    **mlp_params  # unpacks the shared hyperparameters defined earlier
                ))
            ])

            # Train the model using balanced sample weights
            model.fit(
                X_train[reduced_features], y_train,
                classifier__sample_weight=sample_weights
            )

            # Evaluate validation performance
            results = evaluate_model(
                model, X_val[reduced_features], y_val
            )

            # Store the trained model
            mlp_models[(model_name, seed)] = model

            # Store the evaluation results
            mlp_results.append({
                "Model": model_name,
                "Seed": seed,
                **results  # unpacks the evaluation metrics dictionary into a new dictionary with the model name and seed
            })

            print(f"Model {model_name} (seed {seed}) completed.")

    # Convert validation results into a DataFrame
    mlp_results_df = pd.DataFrame(mlp_results)

    print(mlp_results_df.round(4))

    # Check the number of training epochs for each model
    for (model_name, seed), model in mlp_models.items():  # Retrieve each trained pipeline and its corresponding model name and seed
        classifier = model.named_steps["classifier"]  # Access the fitted neural network within the pipeline

        print(f"Model {model_name} (seed {seed}): "
              f"{classifier.n_iter_} epochs")   # The number of training epochs completed

    # Calculate mean validation performance for each architecture
    mlp_mean = mlp_results_df.groupby("Model")[comparison_metrics].mean()

    # Calculate standard deviation across random seeds
    mlp_std = mlp_results_df.groupby("Model")[comparison_metrics].std()

    print("Mean Validation Performance")
    print(mlp_mean.round(4))

    print("Standard Deviation of Validation Performance")
    print(mlp_std.round(4))

    # Compare mean AP and F1-score across architectures
    nn_metrics = ["Average Precision", "F1-score"]


    # Make a bar plot
    mlp_mean[nn_metrics].plot(
        kind="bar",
        yerr=mlp_std[nn_metrics],  # error bars (one standard deviation above and below the mean)
        figsize=(8, 5),
        width=0.7,
        capsize=4  # Add horizontal caps to error bars
    )


    # Formatting
    plt.title("Neural Network Architecture Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.ylim(0, 0.3)
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()

    # Save figure
    save_figure("neural_network_comparison.png")

    # Select the architecture with the highest mean average precision
    selected_architecture = mlp_mean["Average Precision"].idxmax()

    # Retrieve the representative trained model
    model_c = mlp_models[(selected_architecture, 290)]

    print("Selected architecture:", selected_architecture)
    print("Hidden layers:", architectures[selected_architecture])
    print("Mean Average Precision:",
          round(mlp_mean.loc[selected_architecture, "Average Precision"], 4))
    print("Random seed:", 290)

    # Evaluate the selected neural network
    c_results = evaluate_model(
        model_c, X_val[reduced_features], y_val
    )

    print(pd.Series(c_results).round(4))

    # Display the confusion matrix for the selected neural network
    plot_confusion_matrix(
        model_c, X_val[reduced_features], y_val,
        f"Neural Network - Model {selected_architecture} (Seed 290)",
        "validation_model_c_confusion_matrix.png"
    )

    print("\n9. Model comparison and selection")

    # Combine validation results from all models
    model_comparison = pd.DataFrame({
        "Baseline": baseline_results,
        "Model A1": a1_results,
        "Model A2": a2_results,
        "Model A3": a3_results,
        "Model B": b_results,
        "Model C": c_results
    }).T

    print(model_comparison.round(4))

    # Select metrics for overall model comparison
    overall_metrics = [
        "Average Precision", "F1-score", "Recall", "Precision"
    ]

    # Visualize validation performance (bar plot)
    model_comparison[overall_metrics].plot(
        kind="bar",
        figsize=(10, 5),
        width=0.8
    )

    # Formatting
    plt.title("Overall Model Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.ylim(0, 1)  # Display the full possible range of the evaluation metrics
    plt.xticks(rotation=0)
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))  # Place the legend outside the plotting area
    plt.tight_layout()  # Help prevent labels and the legend from being cut off

    # Save figure
    save_figure("overall_model_comparison.png")

    # Compare the effects of feature reduction
    feature_comparison = model_comparison.loc[
        ["Model A1", "Model A2"], overall_metrics
    ].copy()

    # Calculate changes in performance after feature reduction
    feature_comparison.loc["Difference (A2 - A1)"] = (
        feature_comparison.loc["Model A2"] - feature_comparison.loc["Model A1"]
    )

    print(feature_comparison.round(4))

    # Compare the effects of removing age
    age_comparison = model_comparison.loc[
        ["Model A2", "Model A3"], overall_metrics
    ].copy()

    # Calculate changes in performance after removing age
    age_comparison.loc["Difference (A3 - A2)"] = (
        age_comparison.loc["Model A3"] - age_comparison.loc["Model A2"]
    )

    print(age_comparison.round(4))

    # Compare models using the same reduced feature set
    complexity_comparison = model_comparison.loc[
        ["Model A2", "Model B", "Model C"], overall_metrics
    ].copy()

    print(complexity_comparison.round(4))

    # Calculate performance differences relative to logistic regression
    complexity_differences = (
        complexity_comparison.loc[["Model B", "Model C"]] - complexity_comparison.loc["Model A2"]
    )

    complexity_differences.index = [
        "Difference (B - A2)",
        "Difference (C - A2)"
    ]

    print(complexity_differences.round(4))

    # Identify the model with the highest validation average precision
    selected_model_name = model_comparison["Average Precision"].idxmax()

    print("Selected model:", selected_model_name)
    print("\nValidation Performance:")
    print(model_comparison.loc[selected_model_name].round(4))

    # Verify that Model C was selected
    if selected_model_name != "Model C":
        raise RuntimeError(
            f"Expected Model C, but selected {selected_model_name}. "
            "Check the dataset and package versions before final evaluation."
        )

    # Assign the selected model and its feature set
    final_model = model_c
    final_features = reduced_features.copy()

    print("Selected architecture:", selected_architecture)
    print("Hidden layers:", architectures[selected_architecture])
    print("Random seed:", 290)
    print("Selected features:", final_features)

    print("\n10. Save trained model")

    # Create the output directory if it does not already exist
    output_dir = DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)  # Create the directory if it does not already exist (w/out raising an error if it exists

    # Save the fitted model pipeline
    joblib.dump(final_model, output_dir / "final_model.joblib")

    # Save the selected feature set
    joblib.dump(final_features, output_dir / "final_features.joblib")

    # Save validation performance for comparison in Notebook 4
    model_comparison.to_csv(output_dir / "validation_results.csv")

    print("Final model pipeline and feature set saved successfully.")


if __name__ == "__main__":
    main()
