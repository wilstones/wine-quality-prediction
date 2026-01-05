"""
Data Preprocessing Module for Wine Quality Prediction

This module contains functions for loading, cleaning, and preprocessing
wine quality data for machine learning models.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import warnings
warnings.filterwarnings('ignore')


def load_wine_data(filepath):
    """
    Load wine quality dataset from file
    
    Parameters:
    -----------
    filepath : str
        Path to the wine quality CSV file
    
    Returns:
    --------
    pandas.DataFrame
        Loaded wine quality data
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Data loaded successfully: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None


def check_data_quality(df):
    """
    Perform data quality checks
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    
    Returns:
    --------
    dict
        Data quality report
    """
    report = {
        'shape': df.shape,
        'missing_values': df.isnull().sum().to_dict(),
        'duplicates': df.duplicated().sum(),
        'data_types': df.dtypes.to_dict(),
        'statistics': df.describe().to_dict()
    }
    
    # Check for missing values
    missing_pct = (df.isnull().sum() / len(df)) * 100
    report['missing_percentage'] = missing_pct.to_dict()
    
    # Check for outliers using IQR method
    outliers = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outlier_count = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
        outliers[col] = outlier_count
    report['outliers'] = outliers
    
    return report


def handle_missing_values(df, strategy='mean', threshold=0.5):
    """
    Handle missing values in the dataset
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    strategy : str
        Imputation strategy ('mean', 'median', 'mode', 'drop')
    threshold : float
        Threshold for dropping columns with too many missing values
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with handled missing values
    """
    df_processed = df.copy()
    
    # Drop columns with too many missing values
    missing_pct = df_processed.isnull().sum() / len(df_processed)
    cols_to_drop = missing_pct[missing_pct > threshold].index
    if len(cols_to_drop) > 0:
        print(f"Dropping columns with >{threshold*100}% missing: {list(cols_to_drop)}")
        df_processed = df_processed.drop(columns=cols_to_drop)
    
    # Impute remaining missing values
    if strategy == 'drop':
        df_processed = df_processed.dropna()
    else:
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        categorical_cols = df_processed.select_dtypes(include=['object']).columns
        
        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy=strategy if strategy != 'mode' else 'most_frequent')
            df_processed[numeric_cols] = imputer_num.fit_transform(df_processed[numeric_cols])
        
        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            df_processed[categorical_cols] = imputer_cat.fit_transform(df_processed[categorical_cols])
    
    return df_processed


def remove_outliers(df, columns=None, method='iqr', threshold=1.5):
    """
    Remove outliers from the dataset
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    columns : list
        Columns to check for outliers (None for all numeric columns)
    method : str
        Method for outlier detection ('iqr', 'zscore')
    threshold : float
        Threshold for outlier detection
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with outliers removed
    """
    df_processed = df.copy()
    
    if columns is None:
        columns = df_processed.select_dtypes(include=[np.number]).columns
    
    if method == 'iqr':
        for col in columns:
            Q1 = df_processed[col].quantile(0.25)
            Q3 = df_processed[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            df_processed = df_processed[(df_processed[col] >= lower_bound) & 
                                        (df_processed[col] <= upper_bound)]
    
    elif method == 'zscore':
        from scipy import stats
        for col in columns:
            z_scores = np.abs(stats.zscore(df_processed[col]))
            df_processed = df_processed[z_scores < threshold]
    
    print(f"Removed {len(df) - len(df_processed)} outliers ({method} method)")
    return df_processed


def create_features(df):
    """
    Create new features from existing ones
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    
    Returns:
    --------
    pandas.DataFrame
        Dataframe with new features
    """
    df_features = df.copy()
    
    # Example feature engineering for wine data
    if 'fixed acidity' in df.columns and 'volatile acidity' in df.columns:
        df_features['total_acidity'] = df['fixed acidity'] + df['volatile acidity']
    
    if 'free sulfur dioxide' in df.columns and 'total sulfur dioxide' in df.columns:
        df_features['sulfur_dioxide_ratio'] = df['free sulfur dioxide'] / (df['total sulfur dioxide'] + 1)
    
    if 'citric acid' in df.columns and 'fixed acidity' in df.columns:
        df_features['citric_acid_ratio'] = df['citric acid'] / (df['fixed acidity'] + 1)
    
    if 'alcohol' in df.columns and 'residual sugar' in df.columns:
        df_features['alcohol_sugar_ratio'] = df['alcohol'] / (df['residual sugar'] + 1)
    
    return df_features


def select_features(X, y, k=10, method='f_classif'):
    """
    Select top k features based on statistical tests
    
    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Target vector
    k : int
        Number of features to select
    method : str
        Feature selection method ('f_classif', 'mutual_info')
    
    Returns:
    --------
    tuple
        Selected features and selector object
    """
    if method == 'f_classif':
        selector = SelectKBest(f_classif, k=k)
    elif method == 'mutual_info':
        selector = SelectKBest(mutual_info_classif, k=k)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    X_selected = selector.fit_transform(X, y)
    
    return X_selected, selector


def scale_features(X_train, X_test=None, method='standard'):
    """
    Scale features using specified method
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    X_test : array-like
        Test features (optional)
    method : str
        Scaling method ('standard', 'minmax', 'robust')
    
    Returns:
    --------
    tuple
        Scaled features and scaler object
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    X_train_scaled = scaler.fit_transform(X_train)
    
    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, scaler
    
    return X_train_scaled, scaler


def prepare_data(df, target_col='quality', test_size=0.2, random_state=42):
    """
    Prepare data for modeling
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe
    target_col : str
        Name of target column
    test_size : float
        Proportion of test set
    random_state : int
        Random seed
    
    Returns:
    --------
    tuple
        X_train, X_test, y_train, y_test
    """
    # Separate features and target
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Convert to binary classification if needed
    if len(y.unique()) > 2:
        # Convert to binary: above median = 1, below median = 0
        median_quality = y.median()
        y = (y > median_quality).astype(int)
        print(f"Converted to binary classification (threshold: {median_quality})")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    print(f"Class distribution - Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")
    
    return X_train, X_test, y_train, y_test


def load_and_preprocess_data(filepath, scale=True, handle_outliers=False):
    """
    Complete pipeline for loading and preprocessing data
    
    Parameters:
    -----------
    filepath : str
        Path to data file
    scale : bool
        Whether to scale features
    handle_outliers : bool
        Whether to remove outliers
    
    Returns:
    --------
    tuple
        Preprocessed train and test sets
    """
    # Load data
    df = load_wine_data(filepath)
    if df is None:
        return None
    
    # Check data quality
    quality_report = check_data_quality(df)
    print(f"Missing values: {sum(quality_report['missing_values'].values())}")
    print(f"Duplicates: {quality_report['duplicates']}")
    
    # Handle missing values
    df = handle_missing_values(df, strategy='mean')
    
    # Remove outliers if specified
    if handle_outliers:
        df = remove_outliers(df, method='iqr')
    
    # Create features
    df = create_features(df)
    
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df)
    
    # Scale features if specified
    if scale:
        X_train, X_test, scaler = scale_features(X_train, X_test)
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Example usage
    print("Wine Quality Data Preprocessing")
    print("=" * 50)
    
    # Example with synthetic data
    np.random.seed(42)
    data = {
        'fixed acidity': np.random.randn(1000) * 2 + 7,
        'volatile acidity': np.random.randn(1000) * 0.2 + 0.5,
        'citric acid': np.random.randn(1000) * 0.1 + 0.3,
        'residual sugar': np.random.randn(1000) * 3 + 2,
        'chlorides': np.random.randn(1000) * 0.02 + 0.08,
        'free sulfur dioxide': np.random.randn(1000) * 10 + 30,
        'total sulfur dioxide': np.random.randn(1000) * 30 + 100,
        'density': np.random.randn(1000) * 0.002 + 0.996,
        'pH': np.random.randn(1000) * 0.2 + 3.3,
        'sulphates': np.random.randn(1000) * 0.1 + 0.6,
        'alcohol': np.random.randn(1000) * 1 + 10,
        'quality': np.random.randint(3, 9, 1000)
    }
    
    df = pd.DataFrame(data)
    
    # Check data quality
    report = check_data_quality(df)
    print(f"\nData shape: {report['shape']}")
    
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df)
    print(f"\nPrepared data shapes:")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
