import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from helper import get_class_weights

class UniversalWeightedClassifierWrapper(BaseEstimator, ClassifierMixin):
    """
    A universal wrapper that dynamically initializes a classifier and calculates 
    and applies sample weights WITHIN its fit method, ensuring per-fold weighting.
    
    Supports: 
        Logistic Regression
        HistGradientBoosting
        Extra Trees
        XGBoost
        LightGBM
        CatBoost 
        (models that support the 'sample_weight' argument in fit).
    """
    
    def __init__(self, model_class, max_weight_ratio=10.0, random_state=42, **kwargs):
        # Store essential parameters
        self.model_class = model_class
        self.max_weight_ratio = max_weight_ratio
        self.random_state = random_state
        self.kwargs = kwargs # Stores all model-specific hyperparams
        
        # Initialize the base estimator dynamically
        # **kwargs ensures all model-specific parameters (lr, depth, etc.) are passed
        self.estimator = self.model_class(random_state=self.random_state, **self.kwargs)

    # Scikit-learn requires parameters defined in __init__ to be stored as attributes 
    # for the estimator. We must handle this manually for dynamic kwargs.
    def get_params(self, deep=True):
        params = super().get_params(deep=deep)
        params['model_class'] = self.model_class
        params['max_weight_ratio'] = self.max_weight_ratio
        params['random_state'] = self.random_state
        # Include kwargs for RandomizedSearchCV to find them
        params.update(self.kwargs)
        return params

    # def set_params(self, **params):
    #     # Update self with new parameters
    #     for key, value in params.items():
    #         if key in ['model_class', 'max_weight_ratio', 'random_state']:
    #             setattr(self, key, value)
    #         else:
    #             self.kwargs[key] = value # Store model-specific params in kwargs

    #     # Re-initialize estimator if hyperparameters have changed
    #     self.estimator = self.model_class(random_state=self.random_state, **self.kwargs)
    #     return self

    def set_params(self, **params):
        # Temp dictionary to hold only the parameters sampled in this specific trial
        new_model_kwargs = {}
        
        # 1. Separate wrapper parameters from model parameters
        for key, value in params.items():
            if key in ['model_class', 'max_weight_ratio', 'random_state']:
                setattr(self, key, value)
            else:
                new_model_kwargs[key] = value # Capture only the model-specific params from this trial
        
        # 2. Introspect the new model's valid parameters
        try:
            # Initialize temporarily to introspect valid arguments
            temp_estimator = self.model_class(random_state=self.random_state) 
            valid_params = set(temp_estimator.get_params(deep=False).keys())
            # Ensure random_state is removed from valid_params if we pass it separately
            valid_params.discard('random_state') 
        except Exception:
            # Fallback if initialization fails
            valid_params = set() 
            
        # 3. Filter the incoming model kwargs against the new model's valid parameters
        filtered_kwargs = {k: v for k, v in new_model_kwargs.items() if k in valid_params}
        
        # 4. CRITICAL FIX: Replace the old accumulated self.kwargs with only the valid, filtered set.
        # This prevents old, irrelevant parameters (like 'l2_regularization' from HGB) 
        # from persisting and causing conflicts when initializing a different model (like LR).
        self.kwargs = filtered_kwargs 
        
        # 5. Re-initialize estimator with the final, filtered parameters
        try:
            self.estimator = self.model_class(random_state=self.random_state, **self.kwargs)
        except Exception as e:
            # This block helps the user debug which parameters caused the final crash
            raise ValueError(
                f"Error re-initializing {self.model_class.__name__}. Parameters passed: {self.kwargs}. "
                f"Original error: {e}"
            ) from e
        
        return self

    def fit(self, X, y=None):
        """
        Calculates sample weights for the current X, y (CV training fold) and 
        passes them as sample_weight to the estimator's fit method.
        """
        # 1. Calculate class weights lookup array (returns NumPy array of weights)
        weights_lookup = get_class_weights(y, max_weight_ratio=self.max_weight_ratio)
        
        # 2. Create the sample weight array corresponding to the current 'y'
        y_array = np.array(y).ravel()
        
        # Use direct NumPy array indexing to map 0s and 1s to their weights.
        # This is safe and robust in parallel processing environments.
        sample_weights = weights_lookup[y_array]
        
        # 3. Fit the model using the calculated sample weights
        self.estimator.fit(X, y_array, sample_weight=sample_weights)
        
        return self

    # Required methods for Scikit-learn compatibility
    def predict(self, X):
        return self.estimator.predict(X)

    def predict_proba(self, X):
        # Checks if the model has predict_proba, otherwise throws error (e.g. IF)
        if hasattr(self.estimator, 'predict_proba'):
            return self.estimator.predict_proba(X)
        elif hasattr(self.estimator, 'decision_function'):
            # For models like SVM/LogReg, return scaled decision function
            # Note: This is NOT probability, but it can be used for ROC/AUPRC
            return self.estimator.decision_function(X).reshape(-1, 1) # Ensure 2D output
        else:
            raise AttributeError(f"Model {self.model_class.__name__} does not support predict_proba.")