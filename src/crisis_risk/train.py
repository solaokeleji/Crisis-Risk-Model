"""Train, compare and save the crisis risk models."""
from asyncio.log import logger
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, roc_auc_score, average_precision_score,
    precision_score, recall_score
)
import logging

logger = logging.getLogger(__name__)

def build_preprocessing_pipeline(X: pd.DataFrame, y: pd.Series):
    """
    Build a preprocessing pipeline for the features and target variable.
    
    Parameters:
    X (pd.DataFrame): The feature dataframe.
    y (pd.Series): The target variable series.
    
    Returns:
    Pipeline: A scikit-learn Pipeline object that preprocesses the data.
    """
    # Automatically detect numerical and categorical columns and assign them to separate numeric and categorical features
    numerical_features = X.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

    # Define separate preprocessing pipelines for both feature types
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine the transformers into a single column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    return preprocessor

# Create Pipleine for 2 models (RF and Log reg) then select the best
def run_model(
    model_name,
    classifier,
    param_grid,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scoring='average_precision',
):
    """Tune a classifier, evaluate it on a held-out test set, and return results."""
    pipeline = Pipeline(steps=[
        ('preprocessor', build_preprocessing_pipeline(X_train, y_train)),
        ('classifier', classifier)
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring=scoring,
        verbose=2,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)
    y_test_prob = best_model.predict_proba(X_test)[:, 1]

    results = {
        'Model': model_name,
        'Best Parameters': grid_search.best_params_,
        'Training Accuracy': accuracy_score(y_train, y_train_pred),
        'CV Score': grid_search.best_score_,
        'Accuracy': accuracy_score(y_test, y_test_pred),
        'Precision': precision_score(y_test, y_test_pred),
        'Recall': recall_score(y_test, y_test_pred),
        'Test ROC-AUC': roc_auc_score(y_test, y_test_prob),
        "Test PR-AUC": average_precision_score(y_test, y_test_prob)
    }

    logger.info (f"Model {model_name} Recall: {results['Recall']:.3f} Test PR-AUC: {results['Test PR-AUC']:.3f}")
    return results, best_model


def train_and_evaluate_models(X: pd.DataFrame, y: pd.Series):
    """Train and evaluate Random Forest and Logistic Regression models."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Random Forest
    rf_classifier = RandomForestClassifier(random_state=42)
    rf_param_grid = {
        'classifier__n_estimators': [50, 100],
        'classifier__max_depth': [None, 10, 20],
        'classifier__min_samples_split': [2, 5],
        'classifier__class_weight': ['balanced', 'balanced_subsample']
    }

    rf_results, rf_best_model = run_model(
        model_name='Random Forest',
        classifier=rf_classifier,
        param_grid=rf_param_grid,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )

    # Logistic Regression
    lr_classifier = LogisticRegression(
        random_state=42,
        class_weight='balanced',
        max_iter=5000
    )
    lr_param_grid = {
        'classifier__C': [0.01, 0.1, 1, 10, 100],
        'classifier__l1_ratio': [0, 1],
        'classifier__solver': ['liblinear']
    }

    lr_results, lr_best_model = run_model(
        model_name='Logistic Regression',
        classifier=lr_classifier,
        param_grid=lr_param_grid,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )
    results = pd.DataFrame([rf_results, lr_results])
    models = {"Random Forest": rf_best_model, "Logistic Regression": lr_best_model}
    return results, models

def save_model(model: Pipeline, model_name: str, output_dir: str = "models"):
    """Save the trained model to disk."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model_file = output_path / f"{model_name}.joblib"
    joblib.dump(model, model_file)
    logger.info(f"Model saved to {model_file}")
    return model_file