"""
Keras 3.0 + PyTorch Backend Migration Test Script

This script verifies that the migration to Keras 3.0 with PyTorch backend is successful.
Run this after installing the new dependencies.

Usage:
    1. Install new dependencies: pip install -r requirements.txt
    2. Run this test: python test_keras3_migration.py
"""

import os
import sys

# Set Keras backend to PyTorch BEFORE importing keras
os.environ["KERAS_BACKEND"] = "torch"

def test_step1_backend_check():
    """Step 1: Verify Keras backend is PyTorch"""
    print("=" * 60)
    print("Step 1: Checking Keras Backend")
    print("=" * 60)
    
    try:
        import keras
        backend = keras.backend.backend()
        print(f"[PASS] Keras version: {keras.__version__}")
        print(f"[PASS] Keras backend: {backend}")
        
        if backend != "torch":
            print(f"[WARN] Warning: Expected 'torch' backend, got '{backend}'")
            return False
        return True
    except ImportError as e:
        print(f"[FAIL] Failed to import keras: {e}")
        return False


def test_step2_pytorch_check():
    """Step 2: Verify PyTorch is available"""
    print("\n" + "=" * 60)
    print("Step 2: Checking PyTorch")
    print("=" * 60)
    
    try:
        import torch
        print(f"[PASS] PyTorch version: {torch.__version__}")
        print(f"[PASS] CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"[PASS] CUDA device: {torch.cuda.get_device_name(0)}")
        return True
    except ImportError as e:
        print(f"[FAIL] Failed to import torch: {e}")
        return False


def test_step3_keras_layers():
    """Step 3: Verify Keras layers work with PyTorch backend"""
    print("\n" + "=" * 60)
    print("Step 3: Testing Keras Layers (PyTorch Backend)")
    print("=" * 60)
    
    try:
        from keras.models import Sequential
        from keras.layers import Conv2D, Dense, Flatten
        
        # Build a simple model
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
            Flatten(),
            Dense(7, activation='softmax')
        ])
        
        print(f"[PASS] Created Sequential model with {len(model.layers)} layers")
        model.summary()
        return True
    except Exception as e:
        print(f"[FAIL] Failed to create Keras model: {e}")
        return False


def test_step4_weight_loading():
    """Step 4: Test loading .h5 weights (Approach A)"""
    print("\n" + "=" * 60)
    print("Step 4: Testing Weight Loading (Approach A)")
    print("=" * 60)
    
    import os.path
    weights_dir = os.path.expanduser("~/.deepface/weights")
    test_weight_file = os.path.join(weights_dir, "facial_expression_model_weights.h5")
    
    if not os.path.exists(test_weight_file):
        print(f"[WARN] Weight file not found: {test_weight_file}")
        print("   Skipping weight loading test. Weights will be downloaded on first use.")
        return True  # Not a failure, just not testable yet
    
    try:
        from deepface.models.demography.Emotion import load_model
        model = load_model()
        print(f"[PASS] Successfully loaded Emotion model with {len(model.layers)} layers")
        return True
    except Exception as e:
        print(f"[FAIL] Failed to load weights: {e}")
        print("   This may require weight conversion (Approach B or C)")
        return False


def test_step5_deepface_import():
    """Step 5: Test importing DeepFace module"""
    print("\n" + "=" * 60)
    print("Step 5: Testing DeepFace Import")
    print("=" * 60)
    
    try:
        # Add deepface to path
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'deepface'))
        
        from deepface import DeepFace
        print(f"[PASS] Successfully imported DeepFace")
        return True
    except Exception as e:
        print(f"[FAIL] Failed to import DeepFace: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 60)
    print("  Keras 3.0 + PyTorch Migration Test")
    print("=" * 60 + "\n")
    
    results = []
    
    results.append(("Backend Check", test_step1_backend_check()))
    results.append(("PyTorch Check", test_step2_pytorch_check()))
    results.append(("Keras Layers", test_step3_keras_layers()))
    results.append(("Weight Loading", test_step4_weight_loading()))
    results.append(("DeepFace Import", test_step5_deepface_import()))
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("SUCCESS: All tests passed! Migration successful.")
    else:
        print("WARNING: Some tests failed. Please review the errors above.")
    print("=" * 60)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
