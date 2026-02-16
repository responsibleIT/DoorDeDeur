import RPi.GPIO as GPIO
import cv2
import torch
from ultralytics import RTDETR
from ultralytics.utils.plotting import Annotator

capture_button_pin = 18
exit_button_pin = 31

GPIO.setmode(GPIO.BOARD)
GPIO.setup(capture_button_pin, GPIO.IN)
GPIO.setup(exit_button_pin, GPIO.IN)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

path_to_best = "best.pt"

def capture_image():
    cap1 = cv2.VideoCapture(0)  # First camera
    cap2 = cv2.VideoCapture(1)  # Second camera

    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()

    # Proceed only if both frames are successfully captured
    if (ret1 and ret2) and (frame1 is not None and frame2 is not None):
        # Ensure both frames have the same height before concatenating
        # Example: Resize frame2 to match frame1's height
        height = frame1.shape[0]
        width2 = int(frame2.shape[1] * (height / frame2.shape[0]))
        frame2_resized = cv2.resize(frame2, (width2, height))

        # Now that both frames have the same height, concatenate them horizontally
        frame = cv2.hconcat([frame1, frame2_resized])

        # Save the concatenated image
        cv2.imwrite('captured_image.jpg', frame)

        # Release the camera objects
        cap1.release()
        cap2.release()

        print("Image captured successfully.")

def run_detection(image_path):
    # Load the image
    picture = cv2.imread(image_path)

    if picture is not None:
        print("Image loaded successfully")
    else:
        print("Failed to load image")

    model = RTDETR(path_to_best)
    model.to(device)
    classNames = ["door", "handle"]

    # Process the image
    results = model(picture, stream=True, conf=0.5)

    for r in results:
        boxes = r.boxes
        annotator = Annotator(picture)

        for box in boxes:
            # Extract bounding box coordinates
            b = box.xyxy[0]

            # Extract confidence and class
            confidence = round(int(box.conf) * 100) / 100
            cls = box.cls

            # Draw bounding box
            annotator.box_label(b, classNames[int(cls)], color=(255,0,0))

        # Get the annotated image
        predict_anno = annotator.result()

        # Save the annotated image
        # cv2.imwrite("annotated_image.jpg", predict_anno)

    # print("Annotated image saved successfully.")

try:
    while True:
        if GPIO.input(capture_button_pin) == GPIO.HIGH:
            capture_image()
            run_detection('captured_image.jpg')
        elif GPIO.input(exit_button_pin) == GPIO.HIGH:
            GPIO.cleanup()
            break
except KeyboardInterrupt:
    GPIO.cleanup()
