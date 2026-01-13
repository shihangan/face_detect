import sys
try:
    import tensorflow as tf
except Exception as e:
    print("import_error:", repr(e))
    sys.exit(1)

print("python_executable:", sys.executable)
print("tf_version:", getattr(tf, "__version__", "unknown"))
try:
    print("visible_devices:", tf.config.get_visible_devices())
except Exception as e:
    print("visible_devices_error:", repr(e))
try:
    print("physical_gpus:", tf.config.list_physical_devices("GPU"))
except Exception as e:
    print("physical_gpus_error:", repr(e))