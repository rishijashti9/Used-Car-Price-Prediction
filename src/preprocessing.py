"""
Feature engineering and preprocessing for Used Car Price Prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any


class CarDataPreprocessor:
    """Preprocess and engineer features for car price prediction."""

    def __init__(self):
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler: StandardScaler = StandardScaler()
        self.feature_names: list = []
        self.categorical_columns = ['brand', 'fuel_type', 'transmission', 'body_type']
        self.numerical_columns = ['age', 'mileage', 'engine_size', 'num_owners', 'seats', 'mpg']

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create new features from existing data."""
        df = df.copy()

        # Mileage per year
        df['mileage_per_year'] = df['mileage'] / (df['age'] + 1)

        # Price depreciation indicator (log transform of mileage)
        df['log_mileage'] = np.log1p(df['mileage'])

        # Age squared (for non-linear depreciation)
        df['age_squared'] = df['age'] ** 2

        # Engine power indicator (simplified)
        df['engine_power_indicator'] = df['engine_size'] * 100

        # Is luxury brand
        luxury_brands = ['BMW', 'Mercedes', 'Audi', 'Lexus']
        df['is_luxury'] = df['brand'].isin(luxury_brands).astype(int)

        # Is fuel efficient
        df['is_fuel_efficient'] = (df['mpg'] > df['mpg'].median()).astype(int)

        # Age category
        df['age_category'] = pd.cut(df['age'], bins=[0, 3, 7, 12, 100],
                                     labels=['New', 'Mid', 'Old', 'Very Old'])

        # Mileage category
        df['mileage_category'] = pd.cut(df['mileage'],
                                         bins=[0, 30000, 60000, 100000, float('inf')],
                                         labels=['Low', 'Medium', 'High', 'Very High'])

        return df

    def encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical variables using one-hot encoding."""
        df = df.copy()

        # One-hot encode categorical columns
        for col in self.categorical_columns:
            if col in df.columns:
                if fit:
                    dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                    self.label_encoders[col] = list(dummies.columns)
                else:
                    dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                    # Ensure same columns as during fit
                    for c in self.label_encoders[col]:
                        if c not in dummies.columns:
                            dummies[c] = 0
                    dummies = dummies[self.label_encoders[col]]

                df = pd.concat([df.drop(col, axis=1), dummies], axis=1)

        # Encode age_category and mileage_category
        for col in ['age_category', 'mileage_category']:
            if col in df.columns:
                if fit:
                    le = LabelEncoder()
                    df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    df[col + '_encoded'] = self.label_encoders[col].transform(df[col].astype(str))
                df = df.drop(col, axis=1)

        return df

    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """Scale numerical features."""
        if fit:
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full preprocessing pipeline.

        Parameters:
            df: Raw dataframe
            fit: Whether to fit the transformers (True for training data)

        Returns:
            X: Preprocessed features
            y: Target variable (price)
        """
        # Create features
        df = self.create_features(df)

        # Separate target
        y = df['price'].values

        # Drop target and model_year (age is derived from it)
        df = df.drop(['price', 'model_year'], axis=1)

        # Encode categorical variables
        df = self.encode_categorical(df, fit=fit)

        # Store feature names
        self.feature_names = list(df.columns)

        # Scale features
        X = self.scale_features(df, fit=fit)

        return X, y

    def get_feature_names(self) -> list:
        """Return the list of feature names after preprocessing."""
        return self.feature_names


def prepare_data(df: pd.DataFrame, test_size: float = 0.2,
                 random_state: int = 42) -> Tuple[np.ndarray, np.ndarray,
                                                   np.ndarray, np.ndarray,
                                                   CarDataPreprocessor]:
    """
    Prepare data for model training.

    Parameters:
        df: Raw dataframe
        test_size: Proportion of data for testing
        random_state: Random seed

    Returns:
        X_train, X_test, y_train, y_test, preprocessor
    """
    # Split data first (to prevent data leakage)
    train_df, test_df = train_test_split(df, test_size=test_size,
                                          random_state=random_state)

    # Initialize preprocessor
    preprocessor = CarDataPreprocessor()

    # Preprocess training data (fit=True)
    X_train, y_train = preprocessor.preprocess(train_df, fit=True)

    # Preprocess test data (fit=False)
    X_test, y_test = preprocessor.preprocess(test_df, fit=False)

    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    print(f"Number of features: {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    # Test preprocessing
    df = pd.read_csv('data/used_cars.csv')
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)
    print(f"\nFeature names:\n{preprocessor.get_feature_names()}")
