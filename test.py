from glasses_detector import EyeglassesClassifier
import cv2
classifier = EyeglassesClassifier(base_model="small", pretrained=True).eval()
frame = cv2.imread("path/to/some/image.jpg")
# convert BGR->RGB, PIL, etc
result = classifier.predict(...)
print(result)
