import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from helper import load_data_csv, clean_column_names

def make_correlation_plot(data):
    """
    Creates a correlation heatmap for the features in the given data.

    Parameters
    ----------
    data : pandas.DataFrame
        The data for which to create the correlation heatmap.

    Returns: None
    """

    plt.figure(figsize=(12,10))
    correlation_matrix = data.corr()
    sns.heatmap(correlation_matrix, cmap='coolwarm', annot=False, fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    # Save the plot as a PNG file
    plt.savefig("figures/feature_correlation_heatmap.png")
    # plt.show()

def make_pair_plot(data):
    """
    Creates a pair plot for the top 3 PCA features in the given data, colored by class.

    Parameters
    ----------
    data : pandas.DataFrame
        The data for which to create the pair plot.

    Returns: None
    """
    print("\nCreating Pair Plot for Top 3 PCA Features Colored by Class:\n")
    plt.figure(figsize=(10, 10))
    # The 'hue' parameter colors the points based on the 'Is_Fraud' column
    # 'diag_kind' is set to 'hist' to show the distribution on the diagonal
    sns.pairplot(
        data[['v1', 'v2', 'v3', 'class']],
        vars = ['v1', 'v2','v3',], # Top 3 PCA features
        hue = 'class',
        diag_kind = 'kde', #can also try 'kde',
        palette = ['#1f77b4', '#ff7f0e'] # Use contrasting colors, e.g., blue for 0, orange for 1
    )
    plt.suptitle("Pair Plot of Top 3 PCA Features Colored by Class", y=1.02)
    # Save the plot as a PNG file
    plt.savefig("figures/top_3_pca_feature_pair_plot.png")
    # plt.show()

def exploration_main(data):
    print("\nBeginning Exploration:\n")

    make_correlation_plot(data)

    make_pair_plot(data)

    print("\nExploration Complete!\n")

if __name__ == "__main__":
    data = load_data_csv("data/creditcard.csv")
    data = clean_column_names(data)
    exploration_main(data)