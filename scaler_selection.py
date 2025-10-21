import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis

from helper import load_data_csv, clean_column_names

def run_robustness_check(X):
    """
    Performs statistical analysis to recommend the best scaler based on
    feature distribution robustness.
    """
    print("--- Statistical Robustness Check ---")
    
    # Analyze the most relevant features
    features_to_check = X.columns

    results = []
    
    for col in features_to_check:
        series = X[col].replace([np.inf, -np.inf], np.nan).dropna() # Handle infinities
        
        # 1. Calculate the core stats
        mean_val = series.mean()
        median_val = series.median()
        std_val = series.std()
        
        # 2. Calculate the Interquartile Range (IQR)
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        iqr_val = Q3 - Q1
        
        # 3. Objective Outlier Metric: Mean-Median Difference
        # A large absolute difference indicates heavy skew/outliers.
        mean_median_diff = abs(mean_val - median_val)
        
        # 4. Objective Scaling Metric: Deviation Ratio
        # Measures how much the standard deviation is inflated compared to IQR.
        # High ratio suggests extreme outliers are pulling the STD value up.
        deviation_ratio = std_val / iqr_val if iqr_val else np.nan

        # 5. Determine recommendation based on objective metrics
        # Thresholds: These are heuristics (e.g., if mean/median difference is > 0.5 * STD)
        
        # Heuristic 1: If Mean and Median are far apart (relative to STD)
        if mean_median_diff > 0.25 * std_val:
            recommendation = "RobustScaler (High Outlier/Skew Sensitivity)"
        # Heuristic 2: If the standard deviation is much larger than the IQR
        elif deviation_ratio > 3.0:
            recommendation = "RobustScaler (High Variance/Outlier Inflation)"
        else:
            recommendation = "StandardScaler or MinMaxScaler (Symmetrical/Normal)"

        results.append({
            'Feature': col,
            'Mean': f"{mean_val:.4f}",
            'Median': f"{median_val:.4f}",
            'Mean-Median Diff (Abs)': f"{mean_median_diff:.4f}",
            'STD/IQR Ratio': f"{deviation_ratio:.4f}",
            'Recommendation': recommendation
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv('results/scaler_recommendations.csv', index=False)
    
    print(results_df.to_markdown(index=False))
    print("\n--- Final Recommendation Summary ---")
    
    robust_count = results_df['Recommendation'].str.contains('RobustScaler').sum()
    total_features = len(features_to_check)
    
    if robust_count >= total_features / 2:
        print(f"\n✅ CONCLUSION: {robust_count}/{total_features} features show significant outlier sensitivity.")
        print("   Use the **RobustScaler** in your final pipeline to minimize the impact of extreme values.")
    else:
        print(f"\n✅ CONCLUSION: {robust_count}/{total_features} features show low outlier sensitivity.")
        print("   Start with **MinMaxScaler** (for tree models) or **StandardScaler** (for LogReg/KNN).")

if __name__ == '__main__':
    # Load your actual X_train DataFrame here. 
    # For demonstration, we create mock data.
    data = load_data_csv("data/creditcard.csv")
    data = clean_column_names(data)

    run_robustness_check(data.drop('class', axis=1))

    print("\nScaler Selection Complete!") 