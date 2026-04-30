import joblib
from sklearn.ensemble import RandomForestClassifier

class FeatureEnsembleRF:
    def __init__(self, model_path=None):
        """Initializes the RF model. Paper specifies 100 trees."""
        if model_path:
            self.model = joblib.load(model_path)
        else:
            self.model = RandomForestClassifier(
                n_estimators=100, 
                class_weight='balanced', 
                random_state=42,
                n_jobs=-1
            )

    def train(self, X_train, y_train):
        print("[SYSTEM] Training Level 0 Random Forest Feature Ensemble...")
        self.model.fit(X_train, y_train)
        print("[SYSTEM] RF Training Complete.")

    def save(self, filepath):
        joblib.dump(self.model, filepath)
        
    def predict_proba(self, feature_vector):
        """Returns the probability of the Malignant class."""
        probs = self.model.predict_proba(feature_vector)
        return probs[0][1] # Return probability of class 1