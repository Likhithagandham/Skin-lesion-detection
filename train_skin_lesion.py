from ultralytics import YOLO

# Load pretrained YOLOv8 model (transfer learning)
model = YOLO('yolov8n.pt')

# Train on your custom dataset
results = model.train(
    data='data.yaml',
    epochs=50,              # Start with 50 epochs
    imgsz=640,              # Image size
    batch=16,               # Adjust based on your GPU/RAM
    name='skin_lesion_v1',  # Experiment name
    patience=10,            # Early stopping
    save=True,
    plots=True
)

print("Training complete!")
print(f"Results saved to: runs/detect/skin_lesion_v1/")
