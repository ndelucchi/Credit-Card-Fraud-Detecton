import pandas as pd

from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.under_sampling import EditedNearestNeighbours
from helper import get_training_data

def resampling_main(X_train, y_train, resampling_technique = None):
    """
    Resampling main function.

    Given training data X_train and y_train, apply a chosen resampling technique to balance the data.
    The resampling techniques available are 'SMOTE', 'SMOTETomek', 'BorderlineSMOTE' and 'SMOTEENN'.
    """

    smote = SMOTE(k_neighbors=3, random_state=42)
    if resampling_technique == 'SMOTE':
        """
        SMOTE (Synthetic Minority Over-sampling Technique)

        Method: Oversampling
        Goal: Increase the number of minority class samples.
        Process:
        For each minority sample, SMOTE finds its k nearest neighbors. 
        It then creates a new, synthetic sample by randomly selecting 
        one of those neighbors and placing the new sample somewhere 
        along the line segment connecting the original sample and the 
        selected neighbor.

        Benefits:
        - Helps the model learn decision boundaries better by providing
        more examples of the minority class.
        - Maintains the feature space structure by creating synthetic
        samples rather than duplicating existing ones.

        Drawbacks:
        Can generate synthetic points in areas of the feature space 
        that are close to the majority class, leading to overlap and 
        increasing noise.
        """
        try:
            # Use SMOTE to balance the dataset
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
            
            X_train_resampled = pd.DataFrame(X_train_resampled, columns=X_train.columns)
            y_train_resampled = pd.Series(y_train_resampled, name='class')
            X_train_resampled.to_csv('X_train_resampled_smote.csv', index=False)
            y_train_resampled.to_csv('y_train_resampled_smote.csv', index=False)
            print("Regular SMOTE worked!")
        except Exception as e:
            print(f"Regular SMOTE failed: {e}")


    elif resampling_technique == 'SMOTETomek':
        """
        SMOTETomek (Synthetic Minority Over-sampling Technique with Tomek Links)

        Method: Oversampling followed by Undersampling (Cleaning)

        Goal: Balance the classes and clean up the resulting class boundary.

        Process:
        1. SMOTE is applied to generate synthetic minority samples. 
        2. Tomek Links are used to clean the data. A Tomek Link is a 
        pair of samples (one minority, one majority) that are nearest 
        neighbors to each other. These pairs represent samples that 
        are close to the class boundary. Both samples in the link are 
        removed, thereby extending the boundary separating the classes 
        and removing noise/overlap.

        Advantage: 
        It addresses the class imbalance while improving the separability 
        of the classes by removing ambiguous or noisy instances.
        """
        try:
            # Use SMOTETomek to balance the dataset
            smote_tomek = SMOTETomek(smote=smote,random_state=42)
            X_train_resampled, y_train_resampled = smote_tomek.fit_resample(X_train, y_train) 
            ## run time: ~ 7min
            
            X_train_resampled.to_csv('X_train_resampled_smotetomek.csv', index=False)
            y_train_resampled.to_csv('y_train_resampled_smotetomek.csv', index=False)   
            print("SMOTETomek worked!")
        except Exception as e:
            print(f"SMOTETomek failed: {e}")


    elif resampling_technique == 'BorderlineSMOTE':
        """
        Borderline SMOTE (Borderline Synthetic Minority Over-sampling Technique)

        Method: Targeted Oversampling

        Goal: Focus the oversampling effort only on minority samples that are near the decision boundary.

        Process: 
        Instead of oversampling all minority samples, Borderline 
        SMOTE only synthesizes new data for minority samples that are 
        considered "borderline" or "dangerous." A minority sample is 
        borderline if most of its nearest neighbors are from the 
        majority class. This targeted approach prevents generating 
        synthetic data in the safe, well-separated areas of the 
        minority class, thus avoiding introducing excessive noise 
        and focusing on the areas where the classification is hardest.

        Advantage: 
        More effective than basic SMOTE when the minority class is 
        spread out or highly overlapping, as it targets the 
        difficult-to-classify boundary region.
        """
        try:
            # First oversample
            borderline_smote = BorderlineSMOTE(random_state=42)
            X_resampled, y_resampled = borderline_smote.fit_resample(X_train, y_train)

            # Then clean up with edited nearest neighbours
            enn = EditedNearestNeighbours()
            X_train_resampled, y_train_resampled = enn.fit_resample(X_resampled, y_resampled)
            ## runtime: 52sec

            X_train_resampled.to_csv('X_train_resampled_borderline_smote.csv', index=False)
            y_train_resampled.to_csv('y_train_resampled_borderline_smote.csv', index=False)
            print("Borderline SMOTE worked!")
        except Exception as e:
            print(f"Borderline SMOTE failed: {e}")

    elif resampling_technique == 'SMOTEENN':
        """
        SMOTEENN (Synthetic Minority Over-sampling Technique with Edited Nearest Neighbours)

        Method: Oversampling followed by Undersampling (Cleaning)

        Goal: Balance the classes and aggressively remove noise 
        and instances that are poorly classified.

        Process:
        1. SMOTE is applied to generate synthetic minority samples. 
        2. Edited Nearest Neighbors (ENN) is applied for cleaning. 
        ENN removes a sample if its class label differs from the 
        class label of at least k of its nearest neighbors. This 
        is a more aggressive cleaning method than Tomek Links, often 
        resulting in the removal of more samples from both classes, 
        particularly those that are misclassified or noisy.

        Advantage: 
        Provides a cleaner and often tighter decision boundary than 
        SMOTETomek, as ENN is more effective at removing internal 
        noise within the majority class.
        """
        try:
            # Use SMOTEENN to balance the dataset
            smote_enn = SMOTEENN(random_state=42)
            X_train_resampled, y_train_resampled = smote_enn.fit_resample(X_train, y_train)
            ## runtime: ~ 1min 20sec
            X_train_resampled.to_csv('X_train_resampled_smoteenn.csv', index=False)
            y_train_resampled.to_csv('y_train_resampled_smoteenn.csv', index=False)
            print("SMOTEENN worked!")
        except Exception as e:
            print(f"SMOTEENN failed: {e}")

if __name__ == "__main__":
    X_train, y_train = get_training_data()
    
    resampling_main(X_train, y_train, resampling_technique='SMOTETomek')