from model import train_all_models

if __name__ == "__main__":
    print("=" * 50)
    print("LOGICAL OPERATION NEURAL NETWORK TRAINING")
    print("=" * 50)
    
    # Train all models with 2000 epochs
    train_all_models(epochs=2000)
    
    print("\n" + "=" * 50)
    print("Training completed! Models saved to 'models/' directory")
    print("=" * 50)
