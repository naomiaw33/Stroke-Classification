"""Reproduce the final evaluation from Notebook 4.

Results describe recorded labels in a dataset with provenance concerns,
not clinically validated stroke risk estimates.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # Generate and save evaluation visualizations
import seaborn as sns  # Create visualizations for age-group and misclassification analyses
import joblib  # Load the saved model pipeline and selected feature list from Notebook 3
from pathlib import Path  # File path management

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve  # Calculate precision and recall across different classification thresholds for plotting
)

# Define project-relative paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
FIGURES_DIR = PROJECT_DIR / "figures"


def main():
    # Check that required files exist
    required_files = [
        "X_test.csv", "y_test.csv", "final_model.joblib",
        "final_features.joblib", "validation_results.csv"
    ]
    for filename in required_files:
        if not (DATA_DIR / filename).is_file():
            raise FileNotFoundError(
                f"Missing input: {DATA_DIR / filename}. "
                "Run data_preprocessing.py and model_training.py first."
            )

    print("Note: Results describe recorded labels, not clinical stroke risk.")


    print('\n2. Load data and selected model')

    # Initialize the figures directory
    figures_dir = FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)

    data_dir = DATA_DIR  # Define the data directory

    # Load the test features and target
    X_test = pd.read_csv(data_dir / "X_test.csv")
    y_test = pd.read_csv(data_dir / "y_test.csv").squeeze("columns")  # Convert into pandas Series

    # Check the dimensions of the test set
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    # Check that features and target have the same number of observations
    if not (len(X_test) == len(y_test)):
        raise ValueError('Test features and labels have different lengths.')

    if y_test.ndim != 1 or y_test.isna().any() or set(y_test) != {0, 1}:
        raise ValueError("Expected both binary test labels without missing values.")

    # Check the class distribution
    test_distribution = pd.DataFrame({
        "Count": y_test.value_counts().sort_index(),
        "Percentage (%)": y_test.value_counts(normalize=True).sort_index() * 100
    })

    print(test_distribution.round(2))

    # Load the selected model pipeline and feature set
    final_model = joblib.load(data_dir / "final_model.joblib")
    final_features = joblib.load(data_dir / "final_features.joblib")

    # Verify that all selected features exist in the test set
    if not (all(feature in X_test.columns for feature in final_features)):
        raise ValueError('Selected features are missing from the test set.')

    # Check the loaded model configuration
    classifier = final_model.named_steps["classifier"]

    # Verify the selected model
    if not (type(classifier).__name__ == "MLPClassifier"):
        raise ValueError('Expected an MLPClassifier.')
    if not (classifier.hidden_layer_sizes == (16, 8)):
        raise ValueError('Expected architecture (16, 8).')
    if not (classifier.random_state == 290):
        raise ValueError('Expected random seed 290.')
    if not (list(final_model.feature_names_in_) == final_features):
        raise ValueError('Saved feature order does not match the fitted model.')

    # Verify the model configuration
    print("Classifier:", type(classifier).__name__)
    print("Hidden layers:", classifier.hidden_layer_sizes)
    print("Random seed:", classifier.random_state)
    print("Number of selected features:", len(final_features))
    print("Selected features:", final_features)

    # Load validation results from Notebook 3
    validation_results = pd.read_csv(
        data_dir / "validation_results.csv", index_col=0
    )

    # Extract validation results for the selected model
    final_validation_results = validation_results.loc["Model C"]

    # Display validation performance
    print("Selected Model - Validation Performance")
    print(final_validation_results.round(4))

    print('\n3. Final model evaluation')

    # Select the features required by the final model
    X_test_selected = X_test[final_features]

    # Verify class order
    if not (list(final_model.classes_) == [0, 1]):
        raise ValueError('Expected model classes [0, 1].')

    # Generate class predictions and predicted probabilities
    y_test_pred = final_model.predict(X_test_selected)
    y_test_prob = final_model.predict_proba(X_test_selected)[:, 1]

    # Verify the number of predictions
    print("Number of test observations:", len(y_test))
    print("Number of class predictions:", len(y_test_pred))
    print("Number of predicted probabilities:", len(y_test_prob))

    if not (len(y_test) == len(y_test_pred) == len(y_test_prob)):
        raise ValueError('Prediction lengths do not match test labels.')

    print('\n3.2 Overall test performance')

    # Calculate test set evaluation metrics
    test_results = {
        "Accuracy": accuracy_score(y_test, y_test_pred),  # 	Proportion of all test observations correctly classified
        "Precision": precision_score(y_test, y_test_pred, zero_division=0),  # Proportion of predicted stroke cases that are actual stroke cases
        "Recall": recall_score(y_test, y_test_pred, zero_division=0),  # Proportion of actual stroke cases correctly identified
        "F1-score": f1_score(y_test, y_test_pred, zero_division=0),  # Balance b/w precision and recall (calculated using harmonic mean)
        "ROC-AUC": roc_auc_score(y_test, y_test_prob),  #  Ability to distinguish b/w stroke and non-stroke cases across classification thresholds
        "Average Precision": average_precision_score(y_test, y_test_prob)  # Summary of precision-recall performance across classification thresholds
    }

    # Convert results to a Series
    test_results = pd.Series(test_results)

    # Display test set results
    print("Selected Model - Test Performance")
    print(test_results.round(4))

    print('\n3.3 Confusion matrix')

    # Calculate the confusion matrix
    test_cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])

    print("Test confusion matrix (rows: actual, columns: predicted):")
    print(test_cm)

    # Visualize the confusion matrix
    disp = ConfusionMatrixDisplay(
        confusion_matrix=test_cm,
        display_labels=["No Stroke", "Stroke"]
    )

    # Save and display figure
    disp.plot(cmap="Blues")
    plt.title("Selected Model - Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(figures_dir / "test_confusion_matrix.png",
                dpi=300, bbox_inches="tight")
    plt.close()

    print('\n3.4 Precision-recall curve')

    # Calculate precision and recall across classification thresholds
    precision, recall, thresholds = precision_recall_curve(y_test, y_test_prob)

    # Calculate the no-skill/baseline reference
    stroke_prevalence = y_test.mean()

    # Plot the precision-recall curve
    plt.figure(figsize=(8, 5))

    # Use a step plot to represent discrete changes in precision and recall
    plt.step(recall, precision, where="post",
             label=f"Model C (AP = {test_results['Average Precision']:.4f})")

    # Plot the no-skill/baseline reference
    plt.axhline(y=stroke_prevalence, color="gray", linestyle="--",
                label=f"No-skill reference ({stroke_prevalence:.4f})")

    # Mark performance at the default classification threshold
    plt.scatter(test_results["Recall"], test_results["Precision"],
                color="red", label="Default threshold (0.5)", zorder=3)  # zorder: Pt appears above the plotted line

    # Format and save figure
    plt.title("Selected Model - Test Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "test_precision_recall_curve.png",
                dpi=300, bbox_inches="tight")
    plt.close()

    print('\n4. Generalization performance')

    # Compare validation and test performance (create comparison table)
    validation_test_comparison = pd.DataFrame({
        "Validation": final_validation_results,
        "Test": test_results
    })

    # Calculate the difference between test and validation scores
    validation_test_comparison["Difference"] = (
        validation_test_comparison["Test"] - validation_test_comparison["Validation"]
    )

    print(validation_test_comparison.round(4))

    # Select metrics for visualization
    comparison_metrics = [
        "Average Precision", "F1-score", "Recall", "Precision", "ROC-AUC"
    ]

    # Plot validation and test performance (grouped bar plot)
    validation_test_comparison.loc[
        comparison_metrics, ["Validation", "Test"]
    ].plot(kind="bar", figsize=(10, 5), width=0.7)


    # Format and save figure
    plt.title("Selected Model - Validation vs. Test Performance")
    plt.xlabel("Evaluation Metric")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "validation_test_comparison.png",
                dpi=300, bbox_inches="tight")
    plt.close()

    print('\n5. Classification performance across age groups')

    # Create a DataFrame for age group and misclassification analyses
    test_df = X_test.copy()

    test_df["stroke"] = y_test
    test_df["predicted_stroke"] = y_test_pred
    test_df["stroke_probability"] = y_test_prob

    # Define age group boundaries and labels
    age_bins = [0, 40, 60, float("inf")]
    age_labels = ["0-39", "40-59", "60+"]

    # Assign observations to age groups
    test_df["age_group"] = pd.cut(
        test_df["age"],
        bins=age_bins,
        labels=age_labels,
        right=False  # Lower boundary is included, and upper boundary is excluded
    )

    # Verify that all observations were assigned to an age group
    if not (test_df["age_group"].notna().all()):
        raise ValueError('Some observations could not be assigned an age group.')

    # Verify the age label assignments
    print(test_df[["age", "age_group"]].head())

    print('\n5.2 Class distribution across age groups')

    # Calculate class distribution across age groups
    age_group_distribution = test_df.groupby(
        "age_group", observed=True  # only age groups containing observations are included
    )["stroke"].agg(["count", "sum", "mean"])

    # Rename columns
    age_group_distribution.columns = [
        "Total Cases", "Stroke Cases", "Stroke Rate (%)"
    ]

    # Calculate the number of non-stroke labeled observations
    age_group_distribution["Non-Stroke Cases"] = (
        age_group_distribution["Total Cases"] - age_group_distribution["Stroke Cases"]
    )

    # Convert stroke proportions to percentages
    age_group_distribution["Stroke Rate (%)"] *= 100

    # Reorder columns
    age_group_distribution = age_group_distribution[
        ["Total Cases", "Non-Stroke Cases", "Stroke Cases", "Stroke Rate (%)"]
    ]

    # Show class distribution across age groups results
    print(age_group_distribution.round(2))

    print('\n5.3 Classification performance by age group')

    # PART 1 - Calculate evaluation metrics by age group

    age_group_results = []

    # Separate test_df into the 3 age groups
    for age_group, group in test_df.groupby("age_group", observed=True):
        y_true = group["stroke"]
        y_pred = group["predicted_stroke"]
        y_prob = group["stroke_probability"]

        # Check whether both classes are present
        both_classes = y_true.nunique() == 2

        # Calculate evaluation metrics (checking if at least one stroke case is present)
        results = {
            "Age Group": age_group,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred) if y_pred.sum() > 0 else np.nan,
            "Recall": recall_score(y_true, y_pred) if y_true.sum() > 0 else np.nan,
            "F1-score": f1_score(y_true, y_pred, zero_division=0)
                        if y_true.sum() > 0 else np.nan,
            "ROC-AUC": roc_auc_score(y_true, y_prob) if both_classes else np.nan,
            "Average Precision": average_precision_score(y_true, y_prob)
                                 if both_classes else np.nan
        }

        # Store results
        age_group_results.append(results)

    age_group_performance = pd.DataFrame(age_group_results).set_index("Age Group")

    # Display results
    print(age_group_performance.round(4))

    print('\nAge group confusion counts and false positive rates')

    # PART 2 - Examine classification counts

    age_group_counts = []

    # Calculate confusion matrix counts
    for age_group, group in test_df.groupby("age_group", observed=True):
        tn, fp, fn, tp = confusion_matrix(
            group["stroke"],
            group["predicted_stroke"],
            labels=[0, 1]
        ).ravel()  # converts the two-dimensional array into a one-dimensional array, allowing me to assign each count to a separate variable

        # Store results
        age_group_counts.append({
            "Age Group": age_group,
            "True Negatives": tn,
            "False Positives": fp,
            "False Negatives": fn,
            "True Positives": tp
        })

    age_group_confusion = pd.DataFrame(age_group_counts).set_index("Age Group")

    # Calculate false positive rates across age groups
    age_group_confusion["False Positive Rate (%)"] = ((
        age_group_confusion["False Positives"] /
        (age_group_confusion["False Positives"] + age_group_confusion["True Negatives"]) * 100).round(4)
    )

    # Display results
    print(age_group_confusion)

    # PART 3 - Visualize classification performance

    # Select metrics for visualization
    age_group_metrics = [
        "Average Precision", "F1-score", "Recall", "Precision"
    ]

    # Compare classification performance across age groups (Grouped bar plot)
    age_group_performance[age_group_metrics].plot(
        kind="bar", figsize=(10, 5), width=0.8
    )

    # Format and save figure
    plt.title("Classification Performance Across Age Groups")
    plt.xlabel("Age Group")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "age_group_performance.png",
                dpi=300, bbox_inches="tight")
    plt.close()

    print('\n6. Misclassification analysis')

    # Separate observations based on actual and predicted labels
    true_negatives = test_df[
        (test_df["stroke"] == 0) & (test_df["predicted_stroke"] == 0)
    ]

    false_positives = test_df[
        (test_df["stroke"] == 0) & (test_df["predicted_stroke"] == 1)
    ]

    false_negatives = test_df[
        (test_df["stroke"] == 1) & (test_df["predicted_stroke"] == 0)
    ]

    true_positives = test_df[
        (test_df["stroke"] == 1) & (test_df["predicted_stroke"] == 1)
    ]

    # Summarize classification counts
    classification_counts = pd.Series({
        "True Negatives": len(true_negatives),
        "False Positives": len(false_positives),
        "False Negatives": len(false_negatives),
        "True Positives": len(true_positives)
    }, name="Count")

    # Verify that all test observations are accounted for
    if not (classification_counts.sum() == len(test_df)):
        raise ValueError('Classification counts do not account for all observations.')

    print(classification_counts.to_frame())

    print('\n6.2 Characteristics of misclassified cases')

    # Define numerical predictors
    numerical_features = ["age", "avg_glucose_level", "bmi"]

    # Organize observations by classification outcome
    classification_groups = {
        "True Negatives": true_negatives,
        "False Positives": false_positives,
        "True Positives": true_positives,
        "False Negatives": false_negatives
    }

    # Calculate median values for each classification group
    median_comparison = pd.DataFrame({
        name: group[numerical_features].median()
        for name, group in classification_groups.items()
    })

    print("Median Values by Classification Outcome")
    print(median_comparison.round(2))

    # Calculate interquartile ranges (middle 50% of observations) for each classification group
    iqr_comparison = pd.DataFrame({
        name: (
            group[numerical_features].quantile(0.75) -
            group[numerical_features].quantile(0.25)
        )
        for name, group in classification_groups.items()
    })

    print("Interquartile Ranges by Classification Outcome")
    print(iqr_comparison.round(2))

    # Define binary predictors
    binary_features = ["hypertension", "heart_disease"]

    # Calculate the prevalence of each condition by classification group
    binary_comparison = pd.DataFrame({
        name: group[binary_features].mean() * 100
        for name, group in classification_groups.items()
    })

    print("Prevalence of Conditions by Classification Outcome (%)")
    print(binary_comparison.round(2))

    # Calculate the percentage of missing BMI values by classification group
    bmi_missing_comparison = pd.DataFrame({
        name: {
            "Missing BMI Count": group["bmi"].isna().sum(),
            "Missing BMI (%)": group["bmi"].isna().mean() * 100
        }
        for name, group in classification_groups.items()
    })

    print("Missing BMI Values by Classification Outcome")
    print(bmi_missing_comparison.round(2))

    # Combine classification groups for visualization
    classification_df = pd.concat([
        group.assign(classification_outcome=name)
        for name, group in classification_groups.items()
    ])

    # Define numerical predictor labels
    feature_labels = {
        "age": "Age",
        "avg_glucose_level": "Average Glucose Level",
        "bmi": "BMI"
    }

    # Set up boxplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Generate boxplot for each numerical feature
    for ax, feature in zip(axes, numerical_features):
        sns.boxplot(
            data=classification_df,
            x="classification_outcome",
            y=feature,
            order=list(classification_groups.keys()),
            ax=ax
        )

        # Format boxplots
        ax.set_title(feature_labels[feature])
        ax.set_xlabel("")
        ax.set_ylabel(feature_labels[feature])
        ax.tick_params(axis="x", labelrotation=30)

    fig.suptitle("Numerical Predictor Distributions by Classification Outcome")

    plt.tight_layout()

    # Save figure
    plt.savefig(
        figures_dir / "misclassification_boxplots.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nModel evaluation completed successfully.")
    print("Figures saved to:", FIGURES_DIR)


# Define the script entry point
if __name__ == "__main__":
    main()
