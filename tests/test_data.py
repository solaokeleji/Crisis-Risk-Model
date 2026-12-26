import pandas as pd

from crisis_risk.data import (
    fix_dates_and_duplicates,
    fill_missing_values,
    fix_gender,
    group_ethnicity,
    treat_outliers,
)


def test_fix_dates_and_duplicates():
    # Create a sample dataframe with date columns and duplicate Patient_IDs
    data = pd.DataFrame({
        'Patient_ID': [1, 2, 2, 3],
        'Referral_Date': ['2023-01-01', '2023-01-02', '2023-01-03', '2023-01-04'],
        'Last_Contact_Date': ['2023-01-05', '2023-01-06', '2023-01-07', '2023-01-08'],
        'Discharge_Date': [None, '2023-01-10', '2023-01-11', '2023-01-12']
    })
    cleaned_df = fix_dates_and_duplicates(data)
    assert len(cleaned_df) == 3
    assert cleaned_df['Patient_ID'].duplicated().sum() == 0
    assert cleaned_df['Referral_Date'].notnull().all()
    assert cleaned_df['Last_Contact_Date'].notnull().all()
    assert cleaned_df['Discharge_Date'].isnull().sum() == 1

def test_fill_missing_values():
    # Create a sample dataframe with missing values
    data = {
        'Ethnicity': ['A', 'B', None, 'C'],
        'Referral_Source': ['X', None, 'Y', 'Z'],
        'Primary_Diagnosis': [None, 'D1', 'D2', None],
        'numeric_value': [1.0, 2.0, None, 4.0],
        'Smoking_Status': ['Yes', None, 'No', None],
        'Care_Coordinator_Allocated': [None, 'Coordinator1', None, 'Coordinator2']
    }
    df = pd.DataFrame(data)

    # Apply the fill_missing_values function
    filled_df = fill_missing_values(df)

    # Check that missing values are filled correctly
    assert filled_df.isnull().sum().sum() == 0  # No missing values should remain
    assert filled_df['Ethnicity'].isnull().sum() == 0
    assert filled_df['Referral_Source'].isnull().sum() == 0
    assert filled_df['Primary_Diagnosis'].isnull().sum() == 0
    assert filled_df['numeric_value'].isnull().sum() == 0
    assert filled_df['Smoking_Status'].isnull().sum() == 0
    assert filled_df['Care_Coordinator_Allocated'].isnull().sum() == 0

def test_fix_gender():
    # Create a sample dataframe with gender values
    data = pd.DataFrame({
        'Gender': ['M', 'F', 'male', 'female', 'unknown', None]
    })
    fixed_df = fix_gender(data)
    expected_genders = ['Male', 'Female', 'Male', 'Female', 'Unknown', 'Unknown']
    assert fixed_df['Gender'].tolist() == expected_genders

def test_group_ethnicity():
    # Create a sample dataframe with ethnicity values
    data = pd.DataFrame({
        'Ethnicity': ['Unknown', 'Not Stated', 'A', 'C', 'B']
    })
    grouped_df = group_ethnicity(data)
    expected_ethnicities = ['Unknown/Not Stated', 'Unknown/Not Stated', 'A', 'C', 'B']
    assert grouped_df['Ethnicity'].tolist() == expected_ethnicities

def test_treat_outliers():
    # Create a sample dataframe with outlier values
    data = pd.DataFrame({
        'Age': [15, 20, 30, 100, 200],
        'IMD_Decile': [0, 5, 10, 15, 20],
        'BMI': [10, 20, 30, 40, 100],
        'Days_Since_Last_Contact': [-5, 0, 10, 20, -1],
        'Appointments_Attended_Last12M': [0, 1, 2, 3, 100],
        'DNA_Count_Last12M': [0, 1, 2, 3, 100]
    })
    treated_df = treat_outliers(data)
    assert treated_df['Age'].tolist() == [30, 20, 30, 100, 30]
    assert treated_df['IMD_Decile'].between(1, 10).all()
    assert treated_df['BMI'].tolist() == [30, 20, 30, 40, 30]
    assert treated_df['Days_Since_Last_Contact'].isna().tolist() == [True, False, False, False, True]
    assert treated_df['Appointments_Attended_Last12M'].tolist() == [0, 1, 2, 3, 2]
    assert treated_df['DNA_Count_Last12M'].tolist() == [0, 1, 2, 3, 2]