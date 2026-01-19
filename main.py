import cv2
import torch

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  # You can use other versions like 'yolov5m', 'yolov5l', or 'yolov5x'

# Initialize webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Perform object detection
    results = model(frame)

    # Process results
    for detection in results.xyxy[0]:
        xmin, ymin, xmax, ymax, conf, cls = detection
        class_name = model.names[int(cls)]
        if class_name in ['person', 'bottle', 'cell phone', 'book', 'pen', 'laptop', 'keyboard', 'mouse','penicl']:
            label = f"{class_name} {conf:.2f}"
            cv2.rectangle(frame, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (255, 0, 0), 2)
            cv2.putText(frame, label, (int(xmin), int(ymin) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    cv2.imshow("object classification", frame)
    key = cv2.waitKey(50)
    if key == 27:  # Press 'ESC' to exit
        break

cap.release()
cv2.destroyAllWindows()
