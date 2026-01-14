import os
import sys

# Set backend explicitly (though DeepFace.py does it)
os.environ["KERAS_BACKEND"] = "torch"

try:
    from deepface import DeepFace
    import keras
    print(f"[INFO] Backend: {keras.backend.backend()}")
    
    img_path = "deepface/tests/unit/dataset/img1.jpg"
    print(f"[INFO] Analyzing {img_path}...")
    
    result = DeepFace.analyze(
        img_path=img_path, 
        actions=['emotion'], 
        detector_backend='opencv',
        enforce_detection=False
    )
    
    print("\n[RESULT]")
    print(result)
    print("\n[SUCCESS] Inference verified!")

except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
