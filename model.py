import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os


class LogicalOperationModel:    
    def __init__(self, operation='AND'):
        self.operation = operation.upper()
        self.model = None
        self.model_path = f'models/{self.operation.lower()}_model.h5'
        
    def create_model(self):
        model = keras.Sequential([
            layers.Dense(8, activation='relu', input_shape=(2,)),
            layers.Dense(4, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def get_training_data(self):
        
        # Truth table for 2 inputs
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
        
        if self.operation == 'AND':
            y = np.array([[0], [0], [0], [1]], dtype=np.float32)
        elif self.operation == 'OR':
            y = np.array([[0], [1], [1], [1]], dtype=np.float32)
        elif self.operation == 'XOR':
            y = np.array([[0], [1], [1], [0]], dtype=np.float32)
        else:
            raise ValueError(f"Unknown operation: {self.operation}")
        
        return X, y
    
    def train(self, epochs=1000, verbose=0):
        if self.model is None:
            self.create_model()
        
        X_train, y_train = self.get_training_data()
        
        history = self.model.fit(
            X_train, 
            y_train, 
            epochs=epochs, 
            verbose=verbose,
            batch_size=4
        )
        
        return history
    
    def predict(self, input1, input2):
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        X = np.array([[input1, input2]], dtype=np.float32)
        probability = self.model.predict(X, verbose=0)[0][0]
        prediction = 1 if probability >= 0.5 else 0
        
        return prediction, probability
    
    def save_model(self):
        if self.model is None:
            raise ValueError("No model to save. Train the model first.")
        
        os.makedirs('models', exist_ok=True)
        self.model.save(self.model_path)
        print(f"Model saved to {self.model_path}")
    
    def load_model(self):
        if os.path.exists(self.model_path):
            self.model = keras.models.load_model(self.model_path)
            print(f"Model loaded from {self.model_path}")
            return True
        return False
    
    def evaluate(self):
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        X_test, y_test = self.get_training_data()
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        return loss, accuracy


def train_all_models(epochs=1000):
    operations = ['AND', 'OR', 'XOR']
    
    for op in operations:
        print(f"\nTraining {op} model...")
        model = LogicalOperationModel(op)
        model.create_model()
        history = model.train(epochs=epochs, verbose=0)
        loss, accuracy = model.evaluate()
        model.save_model()
        
        print(f"{op} Model - Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
        
        # Test predictions
        print(f"\n{op} Truth Table:")
        for i in [0, 1]:
            for j in [0, 1]:
                pred, prob = model.predict(i, j)
                print(f"  {i} {op} {j} = {pred} (probability: {prob:.4f})")


if __name__ == "__main__":
    print("Training Logical Operation Models...")
    train_all_models(epochs=2000)
