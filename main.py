import pandas as pd

from helper import load_data_csv, clean_column_names, split_data
from exploration import exploration_main
from feature_engineering import feature_engineering_main
from feature_selection import feature_selection_main
from model_selection import model_selection_main
from hyperparameter_tuning import hyperparameter_tuning_main
from ensemble_model import ensemble_main
from final_model_evaluation import final_model_evaluation_main

def main():
    data = load_data_csv("data/creditcard.csv")
    data = clean_column_names(data)

    exploration_main(data)

    engineered_df = feature_engineering_main(data)

    selected_data = feature_selection_main(engineered_df, 'class')
    selected_columns = list(selected_data.columns)
    selected_columns.append('class') # Add the target column to the list

    engineered_df = pd.read_csv('data/feature_engineered_creditcard.csv')
    selected_df = pd.read_csv('data/feature_selected_creditcard.csv')
    selected_columns = list(selected_df.columns)
    selected_columns.append('class')

    # Split the data
    X_train, X_test, y_train, y_test = split_data(engineered_df[selected_columns])
    ## export to csv
    X_train.to_csv('data/X_train.csv', index=False)
    y_train.to_csv('data/y_train.csv', index=False)
    X_test.to_csv('data/X_test.csv', index=False)
    y_test.to_csv('data/y_test.csv', index=False)

    # Run model selection for both 'weights' and 'resample' class balancing methods
    model_selection_main(X_train, y_train, 'weights')
    model_selection_main(X_train, y_train, 'resample')

    # run hyperparameter tuning for both 'weights' and 'resample' class balancing methods
    hyperparameter_tuning_main(X_train, y_train, balancing_method='weights')
    hyperparameter_tuning_main(X_train, y_train, balancing_method='resample')

    # Train and Tune Ensemble Model
    ensemble_main(X_train, y_train, 'weights')
    ensemble_main(X_train, y_train, 'resample')

    # ## run final model evaluation
    final_model_evaluation_main(X_test, y_test, 'weights')
    final_model_evaluation_main(X_test, y_test, 'resample')

    print('Main Complete!')

if __name__ == "__main__":

    main()