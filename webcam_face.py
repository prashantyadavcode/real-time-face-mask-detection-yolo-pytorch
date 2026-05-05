import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image
from ultralytics import YOLO

from model import get_model

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load Model
model = get_model(num_classes = 2)
model.load_state_dict(torch.load('model.pth'))
model.to(device)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Load YOLO (Detection)
yolo = YOLO('yolov8n.pt')

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Class labels
class_names = ['with_mask', 'without_mask']

# # Load face detector
# face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Start Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # # Convert to grayscale for detection
    # gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # # Detect faces
    # faces = face_cascade.detectMultiScale(
    #     gray,
    #     scaleFactor=1.3,
    #     minNeighbors=5
    # )

    # # Instead of Detecting faces through above process, do it using Mediapipe
    # import mediapipe as mp

    # mp_face_detection = mp.solutions.face_detection
    # face_detection = mp_face_detection.FaceDetection(model_selection = 0, min_detection_confidence = 0.5)

    # for (x, y, w, h) in faces:

    #     # Crop face
    #     face = frame[y:y+h, x:x+w]

    #     # Convert to RGB
    #     face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    #     face_pil = Image.fromarray(face_rgb)

    #     # Transform
    #     input_tensor = transform(face_pil).unsqueeze(0).to(device)

    #     # Prediction
    #     with torch.no_grad():
    #         outputs = model(input_tensor)

    #         probs = torch.softmax(outputs, dim = 1)
    #         confidence, predicted = torch.max(probs, 1)

    #         label = class_names[predicted.item()]
    #         confidence = confidence.item() * 100

    #     # Choose color
    #     color = (0, 255, 0) if label == 'with_mask' else (0, 0, 255)

    #     # Draw bounding box
    #     cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    #     # Put label
    #     text = f'{label} ({confidence:.2f}%)'

    #     cv2.putText(
    #         frame,
    #         text,
    #         (x, y - 10),
    #         cv2.FONT_HERSHEY_SIMPLEX,
    #         0.8,
    #         color,
    #         2
    #     )

    # # Instead of this entire for loop:
    # results = face_detection.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # if results.detections:
    #     for detection in results.detections:
    #         bbox = detection.location_data.relative_bounding_box

    #         h, w, _ = frame.shape
    #         x = int(bbox.xmin * w)
    #         y = int(bbox.ymin * h)
    #         bw = int(bbox.width * w)
    #         bh = int(bbox.height * h)

    #         face = frame[y: y+bh, x:x + bw]
    
    # if face.size == 0:
    #     continue

    # YOLO detection
    results = yolo(frame)

    for result in results:
        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Crop detection region
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            # Convert to RGB
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face_pil = Image.fromarray(face_rgb)

            # Transform
            input_tensor = transform(face_pil).unsqueeze(0).to(device)

            # Classification
            with torch.no_grad():
                outputs = model(input_tensor)

                probs = torch.softmax(outputs, dim = 1)
                confidence, predicted = torch.max(probs, 1)

                label = class_names[predicted.item()]
                confidence = confidence.item() * 100
            
            # Display
            color = (0, 255, 0) if label == 'with_mask' else (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            text = f"{label} ({confidence:.1f}%)"

            cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )


    # Show frame
    cv2.imshow('Face Mask Detection', frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup

cap.release()
cv2.destroyAllWindows()


# Created by - Prashant Yadav