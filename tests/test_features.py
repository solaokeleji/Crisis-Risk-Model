import numpy as np
import pandas as pd

from crisis_risk.features import (add_features, 
                                  drop_unnecessary_columns, 
                                  split_features_target)

def test_add_features():
    # Create a sample dataframe with necessary columns
    data = {
        'GAD7_Score': [0, 6, 11, 16, 22],
        'PHQ9_Score': [0, 6, 11, 16, 27],
        'Age': [20, 30, 40, 55, 70],
        'IMD_Decile': [1, 4, 7, 8, 10],
        'Crisis_Contacts_Last12M': [0, 1, 2, 3, 4],
        'DNA_Count_Last12M': [0, 1, 2, 3, 4],
        'Discharge_Date': [None, '2023-01-01', None, '2023-01-02', None],
        'Outcome_Crisis_Referral_90D': [0, 1, 0, 1, 1]
    }
    df = pd.DataFrame(data)

    # Apply the add_features function
    df_with_features = add_features(df)

    # Check that new features are added correctly
    def test_bands_are_correctly_assigned():
        assert 'GAD7_Category' in df_with_features.columns
        assert 'PHQ9_Category' in df_with_features.columns
        assert 'Age_Group' in df_with_features.columns
        assert 'IMD_Category' in df_with_features.columns
        assert 'Crisis_Contact_Flag' in df_with_features.columns
        assert 'DNA_Count_Flag' in df_with_features.columns
        assert 'Is_Open_Case' in df_with_features.columns

    def test_drop_leaky_columns():
        # patient_id, and post_index_crisis_flag should be dropped
        assert 'Post_Index_Crisis_Flag' not in df_with_features.columns
        assert 'Patient_ID' not in df_with_features.columns 

    def test_split_features_target():
        # Apply the split_features_target function
        X, y = split_features_target(df)

        # Check that features and target are split correctly
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert 'Outcome_Crisis_Referral_90D' not in X.columns
        assert y.name == 'Outcome_Crisis_Referral_90D'
        assert len(X) == len(y) == len(df)
        assert X.shape[1] == len(df.columns) - 1  # One column should be dropped for the target