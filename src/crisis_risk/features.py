"""Build model features from the cleaned data."""
from pyexpat import features

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

target = 'Outcome_Crisis_Referral_90D'

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features to the dataset."""
    df = df.copy()
    # Create a binary feature for crisis referral within 90 days
    df['GAD7_Category'] = pd.cut(
        df['GAD7_Score'], bins=[0, 5, 10, 15, 22],
        labels=['Minimal', 'Mild', 'Moderate', 'Severe'], include_lowest=True
    )
    # PHQ9_Score ranges 0-27: bucket into Minimal / Mild / Moderate / Severe
    df['PHQ9_Category'] = pd.cut(
        df['PHQ9_Score'], bins=[0, 5, 10, 15, 28],
        labels=['Minimal', 'Mild', 'Moderate', 'Severe'], include_lowest=True
    )
    # Group age into bands
    df['Age_Group'] = pd.cut(
        df['Age'], bins=[15, 25, 35, 50, 65, np.inf],
        labels=['16-25', '26-35', '36-50', '51-65', '65+'], right=True
    )

    # Group IMD_Decile into Low (1-3) / Medium (4-7) / High (8-10) deprivation categories
    df['IMD_Category'] = pd.cut(
        df['IMD_Decile'], bins=[0, 3, 7, 10],
        labels=['Low', 'Medium', 'High'], include_lowest=True
    )

    # Flag whether the patient had any crisis contacts in the last 12 months
    df['Crisis_Contact_Flag'] = (df['Crisis_Contacts_Last12M'] > 0).astype(int)

    # Flag patients with a high 'Did Not Attend' rate (above the 40th percentile of DNA_Count_Last12M)
    df['DNA_Count_Flag'] = (df['DNA_Count_Last12M'] > df['DNA_Count_Last12M'].quantile(0.4)).astype(int)

    # Convert Discharge_Date into a binary Is_Open_Case flag (missing date = case still open)
    df['Is_Open_Case'] = df['Discharge_Date'].isnull().astype(int)
    # Drop the raw columns that have been superseded by the new categorical/flag features above,
    # to avoid multicollinearity in the model
    df.drop(
        columns=['GAD7_Score', 'PHQ9_Score', 'Age', 'IMD_Decile', 'Crisis_Contacts_Last12M',
                 'DNA_Count_Last12M', 'Discharge_Date'],
        inplace=True
    )
    
    logger.info("Feature engineering completed.")
    return df

def drop_unnecessary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that are not useful for prediction."""
    df = df.copy()
    # Exclude columns that are not useful for prediction, such as Patient_ID, Referral_Date, Last_Contact_Date,
    # Postcode_District, Post_Index_Crisis_Flag
    df.drop(columns=['Patient_ID', 'Referral_Date', 'Last_Contact_Date', 'Postcode_District', 'Post_Index_Crisis_Flag'], inplace=True)
    logger.info("Dropped unnecessary columns: Patient_ID, Referral_Date, Last_Contact_Date, Postcode_District, Post_Index_Crisis_Flag.")
    return df

def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split the dataset into features and target."""
    df = df.copy()
    features = df.drop(columns=[target]).columns.tolist()
    X = df[features]
    y = df[target]
    logger.info("Split data into features (X) with shape %s and target (y) with shape %s.", X.shape, y.shape)
    return X, y

def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the full feature engineering pipeline."""
    df = add_features(df)
    df = drop_unnecessary_columns(df)
    X, y = split_features_target(df)
    return X, y