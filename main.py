import cv2
import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image

# Load model and processor
model_name = "google/vit-base-patch16-224"

processor = ViTImageProcessor.from_pretrained(model_name)
model = ViTForImageClassification.from_pretrained(model_name)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to access webcam")
    exit()

while True:
    # Read frame
    ret, frame = cap.read()

    if not ret:
        break

    # Convert OpenCV BGR -> RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert to PIL Image
    pil_image = Image.fromarray(rgb_frame)

    # Prepare input
    inputs = processor(images=pil_image, return_tensors="pt")

    # Prediction
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()
    label = model.config.id2label[predicted_class_idx]

    # Draw rectangle
    height, width, _ = frame.shape

    start_point = (50, 50)
    end_point = (width - 50, height - 50)

    color = (0, 255, 0)
    thickness = 2

    cv2.rectangle(frame, start_point, end_point, color, thickness)

    # Display label
    cv2.putText(
        frame,
        f"Object: {label}",
        (60, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show video
    cv2.imshow("Live Object Classification", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()