# WORKSHOP-2-Object detection using web camera
## NAME: ALAGESHWARI V
## REG NO: 212224240010

## AIM:


To perform real-time object detection using YOLOv8 model with a webcam.

## PROCEDURE:

1. Import the required libraries such as Ultralytics, OpenCV, Matplotlib and IPython.

2. Load the YOLOv8 model using YOLO("yolov8m.pt").

3. Open the webcam using cv2.VideoCapture(0).

4. Check whether the webcam is opened successfully.

5. Capture video frames from the webcam.

6. Apply the YOLO model to detect objects with a confidence threshold of 0.60.

7. Display the detected objects with bounding boxes and labels.

8. Continue the detection process for the specified number of frames.

9. Release the webcam after completing the detection.

## CODE

```python
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from IPython.display import clear_output, display

model = YOLO("yolov8m.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
else:
    max_frames = 50
    failed_reads = 0

    try:
        for _ in range(max_frames):
            ret, frame = cap.read()

            if not ret:
                failed_reads += 1
                if failed_reads >= 5:
                    print("Too many consecutive frame failures; stopping.")
                    break
                continue

            failed_reads = 0

            results = model(frame, conf=0.60, verbose=False)
            annotated_frame = results[0].plot()
            annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

            clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.imshow(annotated_frame_rgb)
            ax.set_title("Real-Time Object Detection")
            ax.axis("off")
            display(fig)
            plt.close(fig)

    finally:
        cap.release()
        cv2.destroyAllWindows()
```

## OUTPUT:

<img width="768" height="621" alt="image" src="https://github.com/user-attachments/assets/f9c55cfd-0422-4d45-8632-7d3dcb94eb41" />



## RESULT:
Thus, real-time object detection using the YOLOv8 model and webcam was successfully performed.
