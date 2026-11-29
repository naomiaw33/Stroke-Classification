"""Reproduce the exploratory analysis from Notebook 1.

The dataset has documented provenance concerns. Results describe recorded
labels in this dataset and should not be interpreted as clinical findings.
"""

from pathlib import Path

# Import libraries and configure Matplotlib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns


# Define project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "healthcare-dataset-stroke-data.csv"
FIGURES_DIR = PROJECT_DIR / "figures"


# Function: Saving figures
def save_figure(filename):
    """Save the current figure and release its resources."""
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


# Define the main function
def main():
    # Check if dataset exists
    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Place the original CSV in the project data directory."
        )

    # Create /figures directory if necessary
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load and inspect the dataset
    print("\nLoad and inspect the dataset")

    df = pd.read_csv(DATA_FILE)

    # Validate the input dataset (NOT data cleaning operations)
    required_columns = {
        "id", "gender", "age", "hypertension", "heart_disease",
        "ever_married", "work_type", "Residence_type",
        "avg_glucose_level", "bmi", "smoking_status", "stroke"
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if df.empty or df["stroke"].isna().any() or set(df["stroke"]) != {0, 1}:
        raise ValueError("Expected a nonempty dataset with both binary stroke labels and no missing labels.")

    print("Note: Results describe recorded labels, not verified clinical findings.")
    print(df.head())

    # Check structure of dataset
    print(df.shape)

    df.info()

    # Feature information
    print("\nFeature information")

    # Show feature names and their data types
    feature_info = pd.DataFrame({
        "Feature": df.columns,  # The features of the dataset
        "Data Type": df.dtypes.values  # The datatype of each of these features
    })

    print(feature_info)

    # Missing values
    print("\nMissing values")

    # Count missing values in each column
    missing_counts = df.isnull().sum()

    # Calculate the percentage of missing values
    missing_percent = (missing_counts / len(df)) * 100

    # Create a summary table
    missing_summary = pd.DataFrame({
        "Missing Values": missing_counts,  # The number of missing values in a column
        "Missing (%)": missing_percent.round(2)  # Percent of values that are missing in a column
    })

    print(missing_summary)

    # Count missing BMI values by stroke status
    bmi_missing = df.groupby("stroke")["bmi"].agg(
        Total="size",  # count all observations in the group
        Missing=lambda x: x.isnull().sum()  # count how many BMI values are missing
    )

    # Calculate the percentage of missing BMI values
    bmi_missing["Missing (%)"] = (
        bmi_missing["Missing"] / bmi_missing["Total"] * 100
    ).round(2)

    # Rename the stroke groups
    bmi_missing.index = bmi_missing.index.map({
        0: "No Stroke",
        1: "Stroke"
    })

    print(bmi_missing)

    # Duplicate observations
    print("\nDuplicate observations")

    # Count duplicate rows
    duplicate_count = df.duplicated().sum()  # number of duplicated rows

    print("Number of duplicate rows:", duplicate_count)

    # Check for duplicate observations, excluding patient IDs
    duplicate_features = df.drop(columns="id").duplicated().sum()

    print("Duplicate rows (excluding ID):", duplicate_features)

    # Initial data quality checks
    print("\nInitial data quality checks")

    # Summary statistics for numerical features
    print(df[["age", "bmi", "avg_glucose_level"]].describe())

    # Check unique values in categorical features
    categorical_cols = [  # Categorical features
        "gender", "hypertension", "heart_disease",
        "ever_married", "work_type", "Residence_type",
        "smoking_status", "stroke"
    ]

    # All distinct values in each feature
    for col in categorical_cols:
        print(f"{col}: {df[col].unique()}")

    # Check for invalid negative or zero values in numerical features
    print("Negative ages:", (df["age"] < 0).sum())
    print("Negative or zero BMI:", (df["bmi"] <= 0).sum())
    print("Negative or zero glucose:", (df["avg_glucose_level"] <= 0).sum())

    # Target class distribution
    print("\nTarget class distribution")

    # Count observations in each stroke class
    stroke_counts = df["stroke"].value_counts().sort_index()

    # Calculate the percentage of each class
    stroke_percent = (stroke_counts / len(df)) * 100

    # Create a summary table
    stroke_summary = pd.DataFrame({
        "Count": stroke_counts,
        "Percentage (%)": stroke_percent.round(2)  # Percent of each class out of total observations
    })

    print(stroke_summary)

    # Visualize the distribution of stroke classes
    plt.figure(figsize=(6, 4))

    ax = sns.barplot(  # Bar chart comparing the number of stroke vs no stroke observations
        x=["No Stroke", "Stroke"],
        y=stroke_counts.values
    )

    # Add percentage labels above the bars
    for i, percent in enumerate(stroke_percent.values):
        ax.text(
            i,
            stroke_counts.values[i] + 50,
            f"{percent:.2f}%",
            ha="center"
        )

    # Chart formatting
    plt.title("Distribution of Stroke Classes")
    plt.xlabel("Stroke Status")
    plt.ylabel("Number of Observations")
    plt.ylim(0, stroke_counts.max() * 1.1)

    # Save figure
    save_figure("eda_stroke_class_distribution.png")

    # Numerical feature distributions
    print("\nNumerical feature distributions")

    # Visualize the distribution of patient ages
    plt.figure(figsize=(8, 5))

    sns.histplot(data=df, x="age", binwidth=5)  # The histogram. Each bin contains 5 years

    # Chart formatting
    plt.title("Distribution of Patient Ages")
    plt.xlabel("Age (Years)")
    plt.ylabel("Number of Observations")

    save_figure("eda_age_distribution.png")

    # Summary statistics for patient ages
    print(df["age"].describe())

    # Visualize the distribution of BMI values
    plt.figure(figsize=(8, 5))

    sns.histplot(data=df, x="bmi", binwidth=2)  # The histogram. Each bin contains 2 BMI units

    # Chart formatting
    plt.title("Distribution of Patient BMI")
    plt.xlabel("BMI")
    plt.ylabel("Number of Observations")

    save_figure("eda_bmi_distribution.png")

    # Summary statistics for BMI
    print(df["bmi"].describe())

    # Visualize the distribution of average glucose levels
    plt.figure(figsize=(8, 5))

    sns.histplot(data=df, x="avg_glucose_level", binwidth=5)  # The histogram. Each bin contains 5 units

    # Chart formatting
    plt.title("Distribution of Average Glucose Levels")
    plt.xlabel("Average Glucose Level")
    plt.ylabel("Number of Observations")

    save_figure("eda_glucose_distribution.png")

    # Summary statistics for average glucose levels
    print(df["avg_glucose_level"].describe())

    # Numerical features by stroke status
    print("\nNumerical features by stroke status")

    # Compare age distributions by stroke status
    plt.figure(figsize=(8, 5))

    sns.boxplot(data=df, x="stroke", y="age")   # Boxplot, age distribution separated by stroke vs no stroke

    # Chart formatting
    plt.title("Age Distribution by Stroke Status")
    plt.xlabel("Stroke Status")
    plt.ylabel("Age (Years)")
    plt.xticks([0, 1], ["No Stroke", "Stroke"])  # More descriptive class labels

    # Save figure
    save_figure("eda_age_by_stroke.png")

    # Compare age statistics between stroke classes
    age_summary = df.groupby("stroke")["age"].agg(
        ["count", "mean", "median", "std"]
    )

    print(age_summary.round(2))

    # Compare BMI distributions by stroke status
    plt.figure(figsize=(8, 5))

    sns.boxplot(data=df, x="stroke", y="bmi")  # Boxplot, BMI distribution separated by stroke vs no stroke

    # Chart formatting
    plt.title("BMI Distribution by Stroke Status")
    plt.xlabel("Stroke Status")
    plt.ylabel("BMI")
    plt.xticks([0, 1], ["No Stroke", "Stroke"])  # More descriptive class labels

    save_figure("eda_bmi_by_stroke.png")

    # Compare BMI statistics between stroke classes
    bmi_summary = df.groupby("stroke")["bmi"].agg(
        ["count", "mean", "median", "std"]
    )

    print(bmi_summary.round(2))

    # Compare average glucose levels by stroke status
    plt.figure(figsize=(8, 5))

    sns.boxplot(data=df, x="stroke", y="avg_glucose_level")  # Boxplot, average glucose level distribution separated by stroke vs no stroke

    # Chart formatting
    plt.title("Average Glucose Level by Stroke Status")
    plt.xlabel("Stroke Status")
    plt.ylabel("Average Glucose Level")
    plt.xticks([0, 1], ["No Stroke", "Stroke"])

    # Save figure
    save_figure("eda_glucose_by_stroke.png")

    # Compare glucose level statistics between stroke classes
    glucose_summary = df.groupby("stroke")["avg_glucose_level"].agg(
        ["count", "mean", "median", "std"]
    )

    print(glucose_summary.round(2))

    # Categorical features by stroke status
    print("\nCategorical features by stroke status")

    # Select categorical features
    categorical_cols = [
        "gender",
        "hypertension",
        "heart_disease",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status"
    ]

    # Calculate stroke rates for each category
    for col in categorical_cols:
        stroke_rates = df.groupby(col)["stroke"].agg(
            ["count", "sum", "mean"]  # Sum shows number of observations with a recorded stroke
        )

        stroke_rates["Stroke Rate (%)"] = stroke_rates["mean"] * 100  # Percentage of observations within the category with a recorded stroke

        print(f"\n{col}")
        print(stroke_rates[["count", "sum", "Stroke Rate (%)"]].round(2))

    # Visualize stroke rates for categorical features
    for col in categorical_cols:
        stroke_rates = df.groupby(col)["stroke"].mean() * 100   # Percentage of observations within the category with a recorded stroke

        plt.figure(figsize=(8, 4))

        sns.barplot(
            x=stroke_rates.index,
            y=stroke_rates.values
        )

        plt.title(f"Stroke Rate by {col}")
        plt.xlabel(col)
        plt.ylabel("Stroke Rate (%)")
        plt.xticks(rotation=30)

        save_figure(f"eda_stroke_rate_by_{col.lower()}.png")

    # Stroke rates by age group
    print("\nStroke rates by age group")

    # Create age groups
    age_bins = [0, 20, 40, 60, 80, float("inf")]  # various age ranges. Make sure 80+ is included
    age_labels = ["0-19", "20-39", "40-59", "60-79", "80+"]  # labels for age bins

    # Create a new column (age group) that assigns each observation to an age range
    df["age_group"] = pd.cut(
        df["age"],
        bins=age_bins,
        labels=age_labels,
        right=False  # lower boundary: Included. Upper boundary: Excluded.
                     # Some fractional ages for young children
    )

    # Count stroke and non-stroke observations by age group (create No Stroke and Stroke columns)
    age_class_counts = pd.crosstab(
        df["age_group"],
        df["stroke"]
    )

    # Rename columns for better readability
    age_class_counts = age_class_counts.reindex(columns=[0, 1], fill_value=0)
    age_class_counts = age_class_counts.rename(
        columns={0: "No Stroke", 1: "Stroke"}
    )

    # Calculate total observations and stroke percentages
    # Total number of people in each age group
    age_class_counts["Total"] = age_class_counts["No Stroke"] + age_class_counts["Stroke"]

    # Calculate stroke percentages within each age group
    age_stroke_rates = df.groupby("age_group", observed=True)["stroke"].mean() * 100

    # Add percentages as new column in table
    age_class_counts["Stroke Rate (%)"] = age_stroke_rates.round(2)

    print(age_class_counts)

    # Visualize stroke rates by age group
    plt.figure(figsize=(8, 4))  # Create figure

    # Bar chart of percentages of people within age bins that had a stroke
    ax = sns.barplot(
        x=age_stroke_rates.index,
        y=age_stroke_rates.values
    )

    # Add percentage labels above each bar
    for bar in ax.containers:
        ax.bar_label(bar, fmt="%.2f%%", padding=3)

    # Title and labels
    plt.title("Stroke Rate by Age Group")
    plt.xlabel("Age Group")
    plt.ylabel("Stroke Rate (%)")

    # Add to y-axis limits so percentage labels do not get cut off
    plt.ylim(0, age_stroke_rates.max() * 1.15)

    # Save figure
    save_figure("eda_stroke_rate_by_age.png")

    # Stroke rates by age group and health conditions
    print("\nStroke rates by age group and health conditions")

    # Calculate stroke rates by age group and hypertension
    # Group observations by age group and if they have hypertension
    hypertension_rates = df.groupby(
        ["age_group", "hypertension"],
        observed=True
    )["stroke"].agg(["count", "sum", "mean"])

    # Convert proportion into percentage value
    hypertension_rates["Stroke Rate (%)"] = hypertension_rates["mean"] * 100

    # Show table
    print(
        hypertension_rates[
            ["count", "sum", "Stroke Rate (%)"]
        ].round(2)
    )

    # Create figure
    plt.figure(figsize=(9, 4))

    # Visualize stroke rates by age group and hypertension
    ax = sns.barplot(
        data=df,
        x="age_group",
        y="stroke",
        hue="hypertension", # Create separate bars for patients with and without hypertension
        errorbar=None  # remove confidence intervals
    )

    plt.title("Stroke Rate by Age Group and Hypertension")
    plt.xlabel("Age Group")
    plt.ylabel("Stroke Rate (%)")
    plt.legend(title="Hypertension", labels=["No", "Yes"])

    # Convert y-axis values from proportions to percentages
    ax.yaxis.set_major_formatter(PercentFormatter(1))

    # Save figure
    save_figure("eda_stroke_rate_age_hypertension.png")

    # Calculate stroke rates by age group and heart disease
    # Group observations by age group and if they have heart disease
    heart_disease_rates = df.groupby(
        ["age_group", "heart_disease"],
        observed=True
    )["stroke"].agg(["count", "sum", "mean"])

    # Convert proportion into percentage value
    heart_disease_rates["Stroke Rate (%)"] = heart_disease_rates["mean"] * 100

    # Show table
    print(
        heart_disease_rates[
            ["count", "sum", "Stroke Rate (%)"]
        ].round(2)
    )

    # Create figure
    plt.figure(figsize=(9, 4))

    # Visualize stroke rates by age group and heart disease
    ax = sns.barplot(
        data=df,
        x="age_group",
        y="stroke",
        hue="heart_disease",  # Create separate bars for patients with and without heart disease
        errorbar=None  # remove confidence intervals
    )

    plt.title("Stroke Rate by Age Group and Heart Disease")
    plt.xlabel("Age Group")
    plt.ylabel("Stroke Rate (%)")
    plt.legend(title="Heart Disease", labels=["No", "Yes"])

    # Convert y-axis values from proportions to percentages
    ax.yaxis.set_major_formatter(PercentFormatter(1))

    # Save figure
    save_figure("eda_stroke_rate_age_heart_disease.png")


# Define script's entry point
if __name__ == "__main__":
    main()
