import lightgbm as lgb
import numpy as np
import joblib
from sklearn.metrics import roc_auc_score, sensitivity_score, specificity_score

class EnsembleMetaClassifier:
    def __init__(self, model_path=None):
        """Initialize the LightGBM meta-learner."""
        if model_path:
            self.model = joblib.load(model_path)
        else:
            # Hyperparameters optimized for 10,000 dermoscopic image meta-features
            self.model = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                class_weight='balanced', # Crucial for handling 96% benign / 4% malignant imbalance
                random_state=42
            )
            
    def train(self, X_meta_train, y_train):
        """
        X_meta_train: shape (N, 3) -> [p_effnet, p_swin, p_rf]
        y_train: shape (N,) -> 0 (Benign) or 1 (Malignant)
        """
        print("Training LightGBM Meta-Classifier...")
        self.model.fit(X_meta_train, y_train)
        print("Training complete.")
        
    def save(self, filepath):
        joblib.dump(self.model, filepath)
        print(f"Meta-classifier saved to {filepath}")
        
    def predict_proba(self, X_meta):
        """Returns the probability array for benign vs malignant."""
        return self.model.predict_proba(X_meta)
        
    def evaluate(self, X_meta_test, y_test, threshold=0.10):
        """Evaluates the ensemble against the DCA risk threshold."""
        probs = self.predict_proba(X_meta_test)[:, 1]
        preds = (probs > threshold).astype(int)
        
        auc = roc_auc_score(y_test, probs)
        # Assuming you have a custom sensitivity/specificity metric function
        # sens = sensitivity_score(y_test, preds) 
        # spec = specificity_score(y_test, preds)
        
        return {"AUC-ROC": auc}