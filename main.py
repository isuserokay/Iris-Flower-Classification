import os
import tkinter as tk

from data_loader import DataLoader
from data_exploration import DataExploration
from model_training import ModelTraining
from predictor import IrisPredictor
from gui_iris import IrisGUI


class IrisApplication:
    """Main controller coordinating data loading, training, prediction, and GUI."""

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(__file__), "iris_knn_model.pkl"
            )
        self.model_path = model_path
        self.loader = DataLoader()
        self.data = None
        self.predictor = None

    def prepare_data(self):
        """Load and validate the Iris dataset."""
        self.data = self.loader.load_data()
        self.data = self.loader.validate_data()
        return self.data

    def explore_data(self):
        """Run exploratory data analysis and plots."""
        if self.data is None:
            self.prepare_data()
        explorer = DataExploration(self.data)
        explorer.run_exploration()

    def train_and_save_model(self):
        """Train the KNN model and save it to disk."""
        if self.data is None:
            self.prepare_data()
        trainer = ModelTraining(self.data)
        accuracy = trainer.run_training()
        self.predictor = IrisPredictor(model_path=self.model_path)
        return accuracy

    def ensure_predictor_ready(self):
        """Ensure a trained model exists before launching prediction/GUI."""
        if not os.path.exists(self.model_path):
            print("Saved model not found. Training model first...")
            self.train_and_save_model()
        elif self.predictor is None:
            self.predictor = IrisPredictor(model_path=self.model_path)
        return self.predictor

    def launch_gui(self):
        """Start the Tkinter graphical user interface."""
        self.ensure_predictor_ready()
        root = tk.Tk()
        IrisGUI(root)
        root.mainloop()


if __name__ == "__main__":
    app = IrisApplication()
    # لتشغيل الاستكشاف والتدريب قبل فتح الواجهة، أزيلي التعليق عن السطرين التاليين:
    # app.explore_data()
    # app.train_and_save_model()
    app.launch_gui()