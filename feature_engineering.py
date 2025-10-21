import pandas as pd
import numpy as np
from itertools import combinations

from helper import clean_column_names

def find_best_interactions(df: pd.DataFrame, target_col: str, top_n: int = 5) -> pd.DataFrame:
    """
    Detects the strongest nonlinear (multiplicative) relationships between PCA
    features based on their correlation with the target variable.

    Args:
        df: DataFrame containing PCA features and the target.
        target_col: Name of the target column.
        top_n: The number of best-performing interaction pairs to return.

    Returns:
        A DataFrame listing the top_n feature pairs and their correlation scores.
    """
    print("Finding best nonlinear interactions...")
    # Identify all PCA features (V1 through V28)
    pca_features = [col for col in df.columns if col.startswith('v')]

    # Generate all unique pairs
    feature_pairs = list(combinations(pca_features, 2))
    
    # Target Series for correlation calculation
    target_series = df[target_col]
    
    results = []

    # Iterate, create interaction, and calculate score
    for f1, f2 in feature_pairs:
        # Create the multiplicative interaction feature
        interaction_feature = df[f1] * df[f2]
        
        # Calculate the absolute Spearman Rank Correlation with the target
        # Spearman is used because it's robust to non-linear relationships.
        score = interaction_feature.corr(target_series, method='spearman')
        
        results.append({
            'Feature_1': f1,
            'Feature_2': f2,
            'Feature_Pair': f"{f1} * {f2}",
            'Correlation_Score': abs(score) # Use absolute value to capture strong positive or negative relationships
        })

    # Sort and return top N results
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by='Correlation_Score', ascending=False)
    
    return results_df.head(top_n)

def calc_pca_features(df):
    """
    Calculate new features based on PCA features.

    These features are created by multiplying top N PCA features together,
    capturing the relationship between two key PCA components, and combining PCA
    components with Amount.

    Parameters
    ----------
    df : pandas.DataFrame
        The input dataframe containing the PCA features and the target column.

    Returns
    -------
    pd.DataFrame
        The dataframe with the new features added.
    """
    print("Calculating PCA features...")
    # get list of all pca features
    pca_features = [column for column in df.columns if 'v' in column]
    ## multiply top 3 v columns together
    df['v_top_3'] = df[pca_features[:3]].prod(axis=1)
    ## multiply top 8 v columns together
    df['v_top_8'] = df[pca_features[:8]].prod(axis=1)
    ## multiply all v columns together
    df['v_all'] = df[pca_features].prod(axis=1)

    # Capture relationship between two key PCA components
    df['v14_v12_Ratio'] = df['v17'] / (df['v14'] + 1e-6) # Add small constant to avoid division by zero

    # Combine PCA components with Amount (if the relationship is non-linear)
    df['v14_x_Amount'] = df['v14'] * df['amount'] 

    ## log transform amount
    df['log_Amount'] = np.log1p(df['amount'])

    best_ineractions = find_best_interactions(df, target_col='class', top_n=5)
    for i in best_ineractions.index:
        df[f'{best_ineractions.loc[i, "Feature_1"]}x{best_ineractions.loc[i, "Feature_2"]}'] = df[best_ineractions.loc[i, "Feature_1"]] * df[best_ineractions.loc[i, "Feature_2"]]

    return df

def calc_time_since_last_fraud(df):
    """
    Calculate the time since the last fraud event for each transaction.

    Parameters
    ----------
    df : pandas.DataFrame
        The input dataframe containing the 'Time' and 'Class' columns

    Returns
    -------
    pandas.DataFrame
        The input dataframe with additional columns for time since last fraud
        and its log-transformed equivalent
    """
    print("Calculating time since last fraud...")
    # Create a Series with fraud times present, then forward-fill
    df['last_fraud_time'] = df['time'].where(df['class'] == 1).ffill().shift(1)

    # Calculate difference and convert to seconds
    df['time_since_last_fraud_seconds'] = (df['time'] - df['last_fraud_time'])

    # Handle initial NaNs
    median_time = df['time_since_last_fraud_seconds'].median()
    df['time_since_last_fraud_seconds'].fillna(median_time, inplace=True)

    # Transform time_since_last_fraud_seconds to a log scale
    df['log_time_since_fraud'] = np.log1p(df['time_since_last_fraud_seconds'])

    # Impute NaNs with a neutral value (like the mean or median of the log-transformed data)
    median_log = df['log_time_since_fraud'].median()
    df['log_time_since_fraud'].fillna(median_log, inplace=True)

    return df

def calc_local_velocity(df, window_seconds):
    """
    Calculate local velocity features for a given dataframe.

    Parameters:
    df (pd.DataFrame): The input dataframe containing the 'Time' column.
    window_seconds (int): The size of the time window in seconds.

    Returns:
    pd.DataFrame: The input dataframe with the calculated local velocity features.

    Notes:
    - The 'Time' column is assumed to be in seconds.
    - The 'closed' parameter in the rolling window is set to 'left' to exclude the current transaction.
    - The 'count()' method gives the number of rows within the time window leading up to the current time.
    - The 'shift(-1)' method is used to align the count with the start of the window.
    - The 'fillna(0)' method is used to fill NaNs created by rolling and shifting.
    """
    print(f"Calculating Local Velocity for {window_seconds} seconds")
    # Define the Rolling Time Window (e.g., 30 seconds or 1 minute)
    window_seconds = 15

    # Create the TimeDeltaIndex
    # The 'Time' column is seconds, so we convert it to a Timedelta Series
    time_delta_series = pd.to_timedelta(df['time'], unit='s')

    # Calculate the Global Velocity
    # We set the index to the Timedelta series to enable time-based rolling
    # The 'count()' method gives the number of rows within the time window leading up to the current time.
    df[f'velocity_preceding_{window_seconds}s'] = (
        time_delta_series
        .rolling(window=window_seconds, 
                closed='left', # 'closed=left' excludes the current transaction
                min_periods=0) 
        .count()
        )

    # Calculate succeeding velocity using a reverse-sorted index
    # This calculation is for advanced diagnostics and should be used with caution if not combined.
    df[f'velocity_succeeding_{window_seconds}s'] = (
        time_delta_series
        .rolling(window=window_seconds, 
                closed='right', # 'closed=right' excludes the current transaction
                min_periods=0) 
        .count()
        .shift(-1) # Shift the count up by 1 row to align with the start of the window
    )

    # Fill NaNs created by rolling and shifting (first/last few rows)
    df[f'velocity_preceding_{window_seconds}s'].fillna(0, inplace=True)
    df[f'velocity_succeeding_{window_seconds}s'].fillna(0, inplace=True)

    # Combine the two safe features
    # Add 1 to include the current transaction itself in the overall density count
    df[f'total_local_velocity_{window_seconds}s'] = (
        df[f'velocity_preceding_{window_seconds}s'] + 
        df[f'velocity_succeeding_{window_seconds}s'] + 
        1 # Add 1 to include the current transaction itself
    )

    return df

def calc_cyclical_features(df):
    """
    Convert Time (seconds since first transaction) to actual hours/seconds.
    Calculate time_of_day (time within a 24-hour cycle) and apply Sin/Cos transformation.
    Essential for cyclical data.

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    pandas.DataFrame
    """
    print("Calculating cyclical features...")
    # Convert Time (seconds since first transaction) to actual hours/seconds
    time_seconds = df['time']
    seconds_in_day = 60 * 60 * 24

    # Get the time within a 24-hour cycle (e.g., 0 to 86399 seconds)
    time_of_day = time_seconds % seconds_in_day

    # Apply Sin/Cos transformation (Essential for cyclical data)
    df['time_sin'] = np.sin(2 * np.pi * time_of_day / seconds_in_day)
    df['time_cos'] = np.cos(2 * np.pi * time_of_day / seconds_in_day)

    return df

def feature_engineering_main(df):
    print("Running Feature Engineering:\n")
    # calculate pca-based features
    df = calc_pca_features(df)

    # calculate cyclical features
    df = calc_cyclical_features(df)

    ## calculate time since last fraud for each transaction
    df = calc_time_since_last_fraud(df)

    ## calculate local velocity at 10 and 30 seconds
    df = calc_local_velocity(df, window_seconds= 10)
    df = calc_local_velocity(df, window_seconds= 30)

    # Save the feature-engineered dataset
    df.to_csv("data/feature_engineered_creditcard.csv", index=False)

    print("Feature Engineering Complete")
    return df

if __name__ == "__main__":
    df = pd.read_csv("data/creditcard.csv")
    df = clean_column_names(df)
    df = feature_engineering_main(df)