from model import LogicalOperationModel
import numpy as np


def test_operation(operation, expected_results):    
    print(f"\nTesting {operation} operation...")
    model = LogicalOperationModel(operation)
    
    # Create and train model
    model.create_model()
    model.train(epochs=2000, verbose=0)
    
    # Test all combinations
    test_cases = [(0, 0), (0, 1), (1, 0), (1, 1)]
    all_correct = True
    
    for idx, (i, j) in enumerate(test_cases):
        pred, prob = model.predict(i, j)
        expected = expected_results[idx]
        correct = (pred == expected)
        all_correct = all_correct and correct
        
        status = "✓" if correct else "✗"
        print(f"  {status} {i} {operation} {j} = {pred} (expected: {expected}, prob: {prob:.4f})")
    
    # Evaluate overall accuracy
    loss, accuracy = model.evaluate()
    print(f"  Model Accuracy: {accuracy*100:.2f}%, Loss: {loss:.6f}")
    
    return all_correct


def main():
    print("=" * 60)
    print("LOGICAL CALCULATOR - MODEL TESTS")
    print("=" * 60)
    
    # Expected results for each operation
    tests = {
        'AND': [0, 0, 0, 1],
        'OR': [0, 1, 1, 1],
        'XOR': [0, 1, 1, 0]
    }
    
    results = {}
    for operation, expected in tests.items():
        results[operation] = test_operation(operation, expected)
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    all_passed = all(results.values())
    
    for operation, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{operation}: {status}")
    
    print("=" * 60)
    
    if all_passed:
        print("All tests passed successfully!")
    else:
        print("Some tests failed. Please check the models.")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
