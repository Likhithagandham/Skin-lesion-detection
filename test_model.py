from ultralytics import YOLO
from pathlib import Path

# Load your trained model
print("Loading trained model...")
model = YOLO('trained_model/weights/best.pt')

# Test on test set
print("\n" + "="*50)
print("Testing on test set...")
print("="*50)
results = model.val(
    data='data.yaml',
    split='test'
)

print(f"\n{'='*50}")
print("TEST RESULTS:")
print("="*50)
print(f"mAP50:     {results.box.map50:.3f}")
print(f"mAP50-95:  {results.box.map:.3f}")
print(f"Precision: {results.box.mp:.3f}")
print(f"Recall:    {results.box.mr:.3f}")

# Test on a few sample images
print(f"\n{'='*50}")
print("Testing on sample images...")
print("="*50)
test_images = list(Path('yolo_dataset/images/test').glob('*.jpg'))[:5]

for i, img in enumerate(test_images):
    pred = model(img, save=True, conf=0.25)
    print(f"✅ Processed: {img.name}")

print(f"\n✅ Predictions saved to: runs/detect/predict/")
print(f"✅ Validation results saved to: runs/detect/val/")
