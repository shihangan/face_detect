"""使用示例

from deepface_emotion_detection import (
    analyze_emotion,
    process_video,
    realtime_detection,
)

result = analyze_emotion(
    input_source="tests/example.jpg",
    output_format="xlsx",
    enable_microexpressions=True,
    use_gpu=False,
)
print(result)

process_video(
    input_path="tests/example.mp4",
    fps=30,
    skip_frames=0,
    threads=4,
    enable_microexpressions=True,
    use_gpu=False,
)

realtime_detection(
    camera_index=0,
    display=True,
    save_output=False,
    enable_microexpressions=True,
    use_gpu=False,
)
"""