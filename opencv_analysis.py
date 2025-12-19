from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

def analyze_lesion_abcde(image, bbox):
    """
    Analyze lesion using ABCDE criteria with OpenCV
    bbox: [x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = map(int, bbox)
    lesion = image[y1:y2, x1:x2]
    
    if lesion.size == 0:
        return {}
    
    # Convert to different color spaces
    hsv = cv2.cvtColor(lesion, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(lesion, cv2.COLOR_BGR2GRAY)
    
    # A - Asymmetry Analysis
    height, width = lesion.shape[:2]
    left = lesion[:, :width//2]
    right = cv2.flip(lesion[:, width//2:], 1)
    
    # Resize to match if odd width
    min_width = min(left.shape[1], right.shape[1])
    left = left[:, :min_width]
    right = right[:, :min_width]
    
    asymmetry_score = np.mean(np.abs(left.astype(float) - right.astype(float)))
    
    # B - Border Irregularity
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    border_irregularity = 0
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(largest_contour, True)
        area = cv2.contourArea(largest_contour)
        if area > 0:
            border_irregularity = (perimeter ** 2) / (4 * np.pi * area)
    
    # C - Color Variation
    unique_colors = len(np.unique(hsv[:,:,0].reshape(-1)))
    color_variance = np.var(hsv[:,:,0])
    
    # D - Diameter (in pixels)
    diameter = max(x2 - x1, y2 - y1)
    
    # E - Evolution (would require multiple images over time)
    
    return {
        'asymmetry': asymmetry_score,
        'border_irregularity': border_irregularity,
        'color_variation': unique_colors,
        'color_variance': color_variance,
        'diameter_px': diameter
    }

# Load model
model = YOLO('trained_model/weights/best.pt')

# Process test images
test_images = list(Path('yolo_dataset/images/test').glob('*.jpg'))[:3]

output_dir = Path('opencv_analysis_results')
output_dir.mkdir(exist_ok=True)

print("="*60)
print("YOLO + OpenCV Analysis")
print("="*60)

for img_path in test_images:
    # YOLO Detection
    image = cv2.imread(str(img_path))
    results = model(img_path, conf=0.25)
    
    print(f"\n📷 Image: {img_path.name}")
    
    if len(results[0].boxes) == 0:
        print("   ❌ No lesions detected")
        continue
    
    # Process each detection
    for i, box in enumerate(results[0].boxes):
        bbox = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        class_name = model.names[cls]
        
        # OpenCV Analysis
        abcde = analyze_lesion_abcde(image, bbox)
        
        print(f"\n   Lesion {i+1}: {class_name} (conf: {conf:.2f})")
        print(f"   ├─ Asymmetry Score: {abcde['asymmetry']:.2f}")
        print(f"   ├─ Border Irregularity: {abcde['border_irregularity']:.2f}")
        print(f"   ├─ Color Variation: {abcde['color_variation']} unique hues")
        print(f"   ├─ Color Variance: {abcde['color_variance']:.2f}")
        print(f"   └─ Diameter: {abcde['diameter_px']} pixels")
        
        # Draw enhanced visualization
        x1, y1, x2, y2 = map(int, bbox)
        
        # Color code by class
        colors = {'mel': (0,0,255), 'nv': (0,255,0), 'bcc': (0,165,255), 'bkl': (255,0,0)}
        color = colors.get(class_name, (255,255,255))
        
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # Add label with ABCDE info
        label = f"{class_name} {conf:.2f}"
        label2 = f"Asym:{abcde['asymmetry']:.0f} Border:{abcde['border_irregularity']:.1f}"
        
        cv2.putText(image, label, (x1, y1-25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(image, label2, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    # Save result
    output_path = output_dir / f"analyzed_{img_path.name}"
    cv2.imwrite(str(output_path), image)
    print(f"\n   ✅ Saved to: {output_path}")

print(f"\n{'='*60}")
print(f"✅ Analysis complete! Results in: {output_dir}/")
print("="*60)

from fpdf import FPDF
from datetime import datetime

class PatientReport(FPDF):
    def header(self):
        self.set_font('Helvetica', 'B', 15)
        self.cell(0, 10, 'Automated Skin Lesion Analysis Report', border=True, ln=True, align='C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.cell(0, 10, '⚠️ EDUCATIONAL USE ONLY - NOT A DIAGNOSTIC TOOL', 0, 0, 'C')

def create_report(image_path, lesion_type, confidence, abcde_scores):
    pdf = PatientReport()
    pdf.add_page()
    
    # 1. Patient & Case Info
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 10, f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.cell(0, 10, f"Detected Lesion Type: {lesion_type.upper()}", ln=True)
    pdf.cell(0, 10, f"YOLO Confidence: {confidence:.2f}%", ln=True)
    pdf.ln(10)

    # 2. Insert the Analyzed Image
    # (Assuming image_path is the one saved by OpenCV with bounding boxes)
    pdf.image(image_path, x=10, y=50, w=100)
    pdf.ln(75) # Move cursor below the image

    # 3. ABCDE Findings Table
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 10, 'OpenCV ABCDE Criteria Breakdown:', ln=True)
    pdf.set_font('Helvetica', '', 10)
    
    # Example scores dictionary: {'A': 'Asymmetric', 'B': 'Irregular', ...}
    for criteria, result in abcde_scores.items():
        pdf.cell(40, 8, f"{criteria}:", border=1)
        pdf.cell(100, 8, f"{result}", border=1, ln=True)

    pdf.output("Patient_Analysis_Report.pdf")
    print("Report generated: Patient_Analysis_Report.pdf")

# Example Usage:
# scores = {'Asymmetry': 'High', 'Border': 'Jagged', 'Color': '3+ Hues', 'Diameter': '7.2mm'}
# create_report('result.jpg', 'Melanoma', 89.5, scores)
