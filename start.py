import os
import subprocess
import sys

def main():
    print("=" * 60)
    print("LOGICAL CALCULATOR - QUICK START")
    print("=" * 60)
    
    # Check if models directory exists and has models
    models_exist = (
        os.path.exists('models/and_model.h5') and 
        os.path.exists('models/or_model.h5') and 
        os.path.exists('models/xor_model.h5')
    )
    
    if not models_exist:
        print("\nModels not found. Training models first...")
        print("This will take a minute...\n")
        
        # Train models
        from train import train_all_models
        train_all_models(epochs=2000)
        
        print("\nModels trained successfully!")
    else:
        print("\nModels already exist. Skipping training.")
    
    print("\n🚀 Launching Streamlit app...")
    print("The app will open in your browser at http://localhost:8501")
    print("\nPress Ctrl+C to stop the server\n")
    print("=" * 60)
    
    # Launch streamlit
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])

if __name__ == "__main__":
    main()
