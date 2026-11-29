import subprocess   # Runs each standalone Python script
import sys  # Identifies the Python interpreter currently being used
from pathlib import Path  # Constructs and manages file paths


# Define project paths
PROJECT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = PROJECT_DIR / "scripts"
DATA_FILE = PROJECT_DIR / "data" / "healthcare-dataset-stroke-data.csv"


def main():
    # Define the stages of the experiment
    stages = [
        ("Data Exploration", "data_exploration.py"),
        ("Data Preprocessing", "data_preprocessing.py"),
        ("Model Training", "model_training.py"),
        ("Model Evaluation", "model_evaluation.py")
    ]

    # Verify that the original dataset exists
    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Download the original dataset and place it in the data folder."
        )

    # Verify that all required scripts exist
    for _, script in stages:
        script_path = SCRIPTS_DIR / script

        if not script_path.is_file():
            raise FileNotFoundError(
                f"Required script not found: {script_path}"
            )

    # Create output directories if needed
    # Note: Jupyter notebooks already create their respective output directories, but this makes the expected directory structure explicit
    (PROJECT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    (PROJECT_DIR / "data" / "processed").mkdir(
        parents=True, exist_ok=True  # an error is NOT raised if a directory already exists
    )

    # Execute each stage in sequence
    # flush=True: Immediately displays the progress message before the corresponding script runs
    for i, (stage, script) in enumerate(stages, start=1):
        print(f"\n[{i}/{len(stages)}] {stage}", flush=True)

        # sys.executable: Uses the same Python interpreter and Conda environment that launched main.py
        # str(SCRIPTS_DIR / script): Specifies which Python script to execute
        subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / script)],
            cwd=PROJECT_DIR,  # Ensures that relative paths in your existing code resolve from the project root
            check=True  # Raises an error and stops execution if a stage fails
        )

    print("\nExperiment completed successfully.")
    print("Figures saved to:", PROJECT_DIR / "figures")
    print("Processed data and model files saved to:",
          PROJECT_DIR / "data" / "processed")


# Define the entry point
if __name__ == "__main__":
    main()