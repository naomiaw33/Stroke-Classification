"""Prepare stroke classification data splits and unfitted preprocessors."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# Define project-relative paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "healthcare-dataset-stroke-data.csv"


# Define main function and validate the dataset
def main():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    print("\nLoad and inspect the dataset")
    df = pd.read_csv(DATA_FILE)

    required_columns = {
        "id", "stroke", "age", "avg_glucose_level", "bmi",
        "gender", "ever_married", "work_type", "Residence_type",
        "smoking_status", "hypertension", "heart_disease"
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df.empty or df["stroke"].isna().any() or set(df["stroke"]) != {0, 1}:
        raise ValueError("Expected both binary stroke labels and no missing labels.")

    print(df.head())

    # Check dataset dimensions
    print("Dataset shape:", df.shape)

    # Check data types and missing values
    df.info()

    # Count missing values in each column
    print(df.isnull().sum())

    print("\nSeparate features and target")

    # Separate features and target variable
    X = df.drop(columns=["stroke"])  # remove target variable from features list
    y = df["stroke"]  # Whether someone had a stroke or not

    # Check dimensions
    print("Features shape:", X.shape)
    print("Target shape:", y.shape)

    # Remove patient ID column
    X = X.drop(columns=["id"])

    # Check remaining features
    print("Features shape:", X.shape)
    print("Remaining columns:", X.columns.tolist())  # Show features column names

    print("\nDefine feature groups")

    # Numerical features
    numerical_features = ["age", "avg_glucose_level", "bmi"]

    # Categorical features
    categorical_features = [
        "gender",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status"
    ]

    # Binary features (already encoded as 0 or 1)
    binary_features = ["hypertension", "heart_disease"]

    # Check feature groups
    print("Numerical features:", numerical_features)
    print("Categorical features:", categorical_features)
    print("Binary features:", binary_features)

    print("\nSplit the dataset")

    # Split into training (60%) and temporary (40%) sets
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.4,  # the size of temporary set (future validation and test sets)
        random_state=290,
        stratify=y  # Preserve approximately the original stroke/non-stroke proportions in both sets
    )

    # Split temporary set into validation (20%) and test (20%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,  # Split temporary set in half (20% and 20% of original whole dataset)
        random_state=290,
        stratify=y_temp  # Preserve approximately the original stroke/non-stroke proportions in both sets
    )

    # Check dataset sizes
    print("Training set:", X_train.shape)
    print("Validation set:", X_val.shape)
    print("Test set:", X_test.shape)

    # Check class distribution in each dataset
    for name, target in [("Training", y_train),  # Loops through the training, validation, and test target variables
                         ("Validation", y_val),
                         ("Test", y_test)]:
        print(f"\n{name} set:")
        print("Class counts:")
        print(target.value_counts().sort_index())  #  Count number of observations belonging to each class

        print("Class proportions (%):")
        print((target.value_counts(normalize=True).sort_index() * 100).round(2))  # Calculates the percentage of observations in each class

    print("\nDefine preprocessing steps")

    # Define median imputation for BMI
    bmi_imputer = SimpleImputer(strategy="median")

    # Define one-hot encoding for categorical features
    categorical_encoder = OneHotEncoder(  # convert categorical values into numerical columns that machine learning models can use
        handle_unknown="ignore",  # Prevent errors when validation or test data contains categories not present during training
        sparse_output=False  # Return a regular numpy array instead of a sparse matrix
    )

    # Define standardization for numerical features
    # Standardizes numerical features so they have approximately: Mean = 0, Standard deviation = 1.
    numerical_scaler = StandardScaler()

    # Combine imputation and scaling for numerical features
    numerical_pipeline = Pipeline([
        ("imputer", bmi_imputer),  # Imputation for BMI (fill in missing values)
        ("scaler", numerical_scaler)  # Standardization  for numerical features
    ])

    # Combine preprocessing steps for all feature groups
    # Format: ("name", transformer, columns)
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),  #  Numerical: Median imputation, then standardization
        ("categorical", categorical_encoder, categorical_features),  # Categorical: One-hot encoding
        ("binary", "passthrough", binary_features)  # Binary: Keep existing values
    ])

    print(preprocessor)  # Display preprocessing configuration

    print("\nDefine random forest preprocessing")

    # Preprocessing for logistic regression and neural network (includes standardization)
    scaled_preprocessor = preprocessor

    # Numerical preprocessing without scaling for random forest
    # Random forests do NOT generally require standardized numerical features
    rf_numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Combine preprocessing steps for random forest
    # just like other ColumnTransformer, but excludes numerical scaling
    rf_preprocessor = ColumnTransformer([
        ("numerical", rf_numerical_pipeline, numerical_features),  #  Numerical: Median imputation
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),  # Categorical: One-hot encoding
         categorical_features),
        ("binary", "passthrough", binary_features)  # Binary: Keep existing values
    ])

    print("\nSave data splits and preprocessing configurations")

    # Create a folder for processed data
    output_dir = PROJECT_DIR / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)  # Create missing parent folders, prevent errors if the folder already exists

    # Save training, validation, and test sets as CSV files
    X_train.to_csv(output_dir / "X_train.csv", index=False)  # Do not save row index as an extra column
    X_val.to_csv(output_dir / "X_val.csv", index=False)
    X_test.to_csv(output_dir / "X_test.csv", index=False)

    y_train.to_csv(output_dir / "y_train.csv", index=False)
    y_val.to_csv(output_dir / "y_val.csv", index=False)
    y_test.to_csv(output_dir / "y_test.csv", index=False)

    # Save preprocessing configurations
    joblib.dump(scaled_preprocessor, output_dir / "scaled_preprocessor.joblib")  # For logistic regression and neural network
    joblib.dump(rf_preprocessor, output_dir / "rf_preprocessor.joblib")  # For random forest

    print("Data splits and preprocessing configurations saved successfully.")


if __name__ == "__main__":
    main()
