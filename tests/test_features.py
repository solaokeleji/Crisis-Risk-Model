import numpy as np
import pandas as pd
import pytest

from crisis_risk.features import (add_features, 
                                  drop_unnecessary_columns, 
                                  split_features_target)

TARGET = "Outcome_Crisis_Referral_90D"

@pytest.fixture
def sample_df():
    """Five made-up patients with the columns the feature functions need."""
    return pd.DataFrame({
        "Patient_ID": ["P1", "P2", "P3", "P4", "P5"],
        "Referral_Date": pd.to_datetime(["2023-01-01"] * 5),
        "Last_Contact_Date": pd.to_datetime(["2023-02-01"] * 5),
        "Postcode_District": ["A1", "A2", "A3", "A4", "A5"],
        "Post_Index_Crisis_Flag": [0, 1, 0, 1, 1],
        "GAD7_Score": [0, 6, 11, 16, 21],
        "PHQ9_Score": [0, 6, 11, 16, 27],
        "Age": [20, 30, 40, 55, 70],
        "IMD_Decile": [1, 4, 7, 8, 10],
        "Crisis_Contacts_Last12M": [0, 1, 2, 3, 4],
        "DNA_Count_Last12M": [0, 1, 2, 3, 4],
        "Discharge_Date": pd.to_datetime([None, "2023-01-01", None, "2023-01-02", None]),
        TARGET: [0, 1, 0, 1, 1],
    })


    # Check that new features are added correctly
def test_bands_are_correctly_assigned(sample_df):
    df_with_features = add_features(sample_df)
    assert 'GAD7_Category' in df_with_features.columns
    assert 'PHQ9_Category' in df_with_features.columns
    assert 'Age_Group' in df_with_features.columns
    assert 'IMD_Category' in df_with_features.columns
    assert 'Crisis_Contact_Flag' in df_with_features.columns
    assert 'DNA_Count_Flag' in df_with_features.columns
    assert 'Is_Open_Case' in df_with_features.columns

def test_drop_leaky_columns(sample_df):
    df_with_features = drop_unnecessary_columns(sample_df)
    # patient_id, and post_index_crisis_flag should be dropped
    assert 'Post_Index_Crisis_Flag' not in df_with_features.columns
    assert 'Patient_ID' not in df_with_features.columns 

def test_split_features_target(sample_df):
    df_with_features = add_features(sample_df)
    # Apply the split_features_target function
    X, y = split_features_target(df_with_features)

    # Check that features and target are split correctly
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert TARGET  not in X.columns
    assert y.name == TARGET
    assert len(X) == len(y) == len(df_with_features)
    assert X.shape[1] == len(df_with_features.columns) - 1  # One column should be dropped for the target