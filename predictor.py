import os
import joblib
import pandas as pd


class IrisPredictor:
    """OOP wrapper around the trained KNN pipeline to predict Iris species."""

    FEATURE_COLUMNS = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]

    SPECIES_NAMES = {
        0: "Setosa",
        1: "Versicolor",
        2: "Virginica",
    }

    def __init__(self, model_path=None, model=None):
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(__file__), "iris_knn_model.pkl"
            )
        self.model_path = model_path
        self.model = model
        if self.model is None:
            self.load_model()

    def load_model(self):
        """Load the saved sklearn pipeline from disk."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}"
            )
        self.model = joblib.load(self.model_path)
        return self.model

    def predict(self, sepal_length, sepal_width, petal_length, petal_width):
        """Return (label_index, species_name) for four flower measurements."""
        if self.model is None:
            self.load_model()

        values = [
            float(sepal_length),
            float(sepal_width),
            float(petal_length),
            float(petal_width),
        ]

        if any(v <= 0 for v in values):
            raise ValueError("All measurements must be greater than 0.")

        sample = pd.DataFrame([values], columns=self.FEATURE_COLUMNS)
        raw_pred = self.model.predict(sample)[0]

        try:
            label_idx = int(raw_pred)
            species_name = self.SPECIES_NAMES.get(label_idx, str(raw_pred))
        except (ValueError, TypeError):
            label_idx = None
            species_name = str(raw_pred).capitalize()

        return label_idx, species_name