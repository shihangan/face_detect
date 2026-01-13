from deepface import DeepFace
objs = DeepFace.analyze(
  img_path = r"E:\source\face_detect\deepface\tests\dataset\img1.jpg", actions = ['age', 'gender', 'race', 'emotion']
)
print(objs)
print('\n')
print("-----------------------------------------------------------------------------------------------------------------------")
print('\n')
models = [
    "VGG-Face", "Facenet", "Facenet512", "OpenFace", "DeepFace",
    "DeepID", "ArcFace", "Dlib", "SFace", "GhostFaceNet",
    "Buffalo_L",
]

#result = DeepFace.verify(
#  img1_path = "img1.jpg", img2_path = "img2.jpg", model_name = models[0]
#)
#print(result)

#dfs = DeepFace.find(
#  img_path = "img1.jpg", db_path = "C:/my_db", model_name = models[1]
#)
#print(dfs)
"""
for i in range(len(models)):
    embeddings = DeepFace.represent(
    img_path = r"E:\source\face_detect\deepface\tests\dataset\img1.jpg", model_name = models[i]
    )
    print(embeddings)
    print('\n')
    print("-----------------------------------------------------------------------------------------------------------------------")
    print('\n')
"""
