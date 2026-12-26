"""Smoke tests for train.py."""
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from crisis_risk.train import build_preprocessing_pipeline, run_model, train_and_evaluate_models,save_model

@pytest.fixture
def sample_data():
    # Create a sample dataframe with numerical and categorical features
    rng = np.random.default_rng(seed=42)
    data = {
        'GAD7_Score': rng.integers(0, 22, size=40),
        'PHQ9_Score': rng.integers(0, 27, size=40),
        'Age': rng.integers(16, 80, size=40),
        'IMD_Decile': rng.integers(1, 10, size=40),
        'Crisis_Contacts_Last12M': rng.integers(0, 5, size=40),
        'DNA_Count_Last12M': rng.integers(0, 5, size=40),
        'Discharge_Date': [None, '2023-01-01', None, '2023-01-02', None] * 8,
        'Outcome_Crisis_Referral_90D': rng.integers(0, 2, size=40)
    }
    df = pd.DataFrame(data)
    X = df.drop(columns=['Outcome_Crisis_Referral_90D'])
    y = df['Outcome_Crisis_Referral_90D']
    return X, y

def test_preprocessor_finds_column_types(sample_data):
    X, y = sample_data
    preprocessor = build_preprocessing_pipeline(X, y)
    num_features = preprocessor.transformers[0][2]  # Numerical features
    cat_features = preprocessor.transformers[1][2]  # Categorical features
    assert set(num_features) == {'GAD7_Score', 'PHQ9_Score', 'Age', 'IMD_Decile', 'Crisis_Contacts_Last12M', 'DNA_Count_Last12M'}
    assert set(cat_features) == {'Discharge_Date'}

def test_run_model(sample_data):
    X, y = sample_data
    from sklearn.ensemble import RandomForestClassifier
    param_grid = {'classifier__n_estimators': [10], 'classifier__max_depth': [None]}
    results, best_model = run_model(
        model_name='RandomForest',
        classifier=RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        X_train=X,
        X_test=X,
        y_train=y,
        y_test=y,
        scoring='average_precision'
    )
    assert 'Recall' in results
    assert 'Test PR-AUC' in results
    assert isinstance(best_model, Pipeline)
    assert hasattr(best_model.named_steps['classifier'], 'predict')
    assert isinstance(best_model.named_steps['classifier'], RandomForestClassifier)

    def test_save_model(sample_data, tmp_path):
        X, y = sample_data
        from sklearn.ensemble import RandomForestClassifier
        param_grid = {'classifier__n_estimators': [10], 'classifier__max_depth': [None]}
        results, best_model = run_model(
            model_name='RandomForest',
            classifier=RandomForestClassifier(random_state=42),
            param_grid=param_grid,
            X_train=X,
            X_test=X,
            y_train=y,
            y_test=y,
            scoring='average_precision'
        )
        model_path = save_model(best_model, "Random Forest", output_dir=tmp_path)
        assert model_path.exists()
        assert model_path.name == 'Random Forest.joblib'