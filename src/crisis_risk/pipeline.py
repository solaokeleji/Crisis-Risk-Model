"""Run the full crisis risk pipeline: load, clean, build features, train, save."""
from pathlib import Path
import joblib

from crisis_risk.data import clean_data, load_data, fix_dates_and_duplicates, fill_missing_values, fix_gender, group_ethnicity, treat_outliers
from crisis_risk.features import add_features, drop_unnecessary_columns, split_features_target
from crisis_risk.train import build_preprocessing_pipeline, run_model, train_and_evaluate_models
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


project_root = Path(__file__).resolve().parents[2]
data_path = str(project_root / "data" / "raw" / "Data Scientist - Practical Task - Dataset.xlsx")
model_save_path = str(project_root / "models" / "crisis_risk_model.joblib")

def run_pipeline(data_path: str, model_save_path: str):
    """Run the full crisis risk pipeline."""
    data_path = Path(data_path)
    model_save_path = Path(model_save_path)

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    logger.info("Starting the crisis risk pipeline...")
    """Load, clean, build features, train both models and save the best one."""
    # Load and clean the data
    df = load_data(data_path)
    df = clean_data(df)
    # Build features
    df = add_features(df)
    df = drop_unnecessary_columns(df)
    # Split into features and target
    X, y = split_features_target(df)

    results, models = train_and_evaluate_models(X, y)
    logger.info("Model evaluation completed. Results:\n%s", results.to_string(index=False))
    # print(results.to_string(index=False))

    # Save the model with the highest Test PR-AUC
    best_model_name = results.loc[results['Test PR-AUC'].idxmax(), 'Model']
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models[best_model_name], model_save_path)
    logger.info(f"Best model ({best_model_name}) saved to {model_save_path}")

def main():
    """Entry point for the command line."""
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S')

    run_pipeline(data_path, model_save_path)

if __name__ == "__main__":
    main()
