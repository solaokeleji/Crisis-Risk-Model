"""Load and clean the crisis referral dataset."""
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

DATE_COLUMNS = ["Referral_Date", "Last_Contact_Date", "Discharge_Date"]

def load_data(path: str) -> pd.DataFrame:
    """Load the patient dataset from the Excel file."""
    return pd.read_excel(path, sheet_name="Supporting Dataset")

def fix_dates_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the date columns to dates and drop duplicate patients."""
    df = df.copy()
    df[DATE_COLUMNS] = df[DATE_COLUMNS].apply(pd.to_datetime, errors="coerce")
    df = df.drop_duplicates(subset="Patient_ID", keep="first")
    logger.info("Dropped %d duplicate patients.", df.duplicated(subset="Patient_ID").sum())
    return df

def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in the dataset."""
    df = df.copy()
    df[["Ethnicity", "Referral_Source", "Primary_Diagnosis"]] = df[
        ["Ethnicity", "Referral_Source", "Primary_Diagnosis"]
    ].fillna("Unknown")
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in ["Smoking_Status", "Care_Coordinator_Allocated"]:
        df[col] = df[col].fillna(df[col].mode()[0])
    logger.info("Filled missing values for %d categorical and %d numerical columns.", df.select_dtypes(include=["object"]).columns.size, df.select_dtypes(include=["float64"]).columns.size)
    return df

def fix_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize the gender column."""
    df['Gender'] = (
        df['Gender'].astype(str).str.strip().str.lower().map({
            'm': 'Male',
            'male': 'Male',
            'f': 'Female',
            'female': 'Female'
        })
        .fillna('Unknown')
    )
    return df

def group_ethnicity(df: pd.DataFrame) -> pd.DataFrame:
    """Merge 'Unknown' and 'Not Stated' into one ethnicity group."""
    df = df.copy()
    df['Ethnicity'] = df['Ethnicity'].replace(['Unknown', 'Not Stated'], 'Unknown/Not Stated')
    return df

def treat_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Treat outliers in the dataset."""
    df = df.copy()
    df['Age'] = df['Age'].apply(lambda x: df['Age'].median() if x < 16 or x > df['Age'].quantile(0.99) else x)

    # IMD_Decile should range from 1 to 10; clip values outside that range.
    df['IMD_Decile'] = df['IMD_Decile'].clip(lower=1, upper=10)

    # Replace values above the 99th percentile with the median.
    for col in ['Appointments_Attended_Last12M', 'DNA_Count_Last12M']:
        series = df[col]
        threshold = series.quantile(0.99)
        df.loc[series > threshold, col] = series.median()
        logger.info("Treated outliers in column '%s': replaced values above %.2f with median %.2f.", col, threshold, series.median())

    # Replace BMI values outside the 1st–99th percentile range with the median.
    bmi = df['BMI']
    lower, upper = bmi.quantile(0.01), bmi.quantile(0.99)
    df.loc[(bmi < lower) | (bmi > upper), 'BMI'] = bmi.median()
    logger.info("Treated outliers in column 'BMI': replaced values outside %.2f–%.2f with median %.2f.", lower, upper, bmi.median())

    # Negative values are not possible; mark them as missing.
    df.loc[df['Days_Since_Last_Contact'] < 0, 'Days_Since_Last_Contact'] = np.nan
    
    logger.info("Outlier treatment completed.")
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the crisis referral dataset."""
    df = fix_dates_and_duplicates(df)
    df = fill_missing_values(df)
    df = fix_gender(df)
    df = group_ethnicity(df)
    df = treat_outliers(df)
    logger.info("Data cleaning completed.")
    return df
