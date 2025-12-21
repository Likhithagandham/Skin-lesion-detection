import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import gdown
import os

# Page config
st.set_page_config(
    page_title="Skin Lesion Detection",
    page_icon="🔬",
    layout="wide"
)

@st.cache_resource
def load_model():
    """Load YOLO model (cached for performance)"""
    model_path = 'best.pt'
    
    # Download model if not exists
    if not os.path.exists(model_path):
        st.info("📥 Downloading model (one-time, ~6MB)...")
        file_id = "1gPsR0xNAijKLYPh6AU8vmz4m-GOOFRjJ"
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, model_path, quiet=False)
        st.success("✅ Model downloaded!")
    
    return YOLO(model_path)

def analyze_lesion_abcde(image, bbox):
    """Analyze lesion using ABCDE criteria"""
    x1, y1, x2, y2 = map(int, bbox)
    lesion = image[y1:y2, x1:x2]
    
    if lesion.size == 0:
        return None
    
    hsv = cv2.cvtColor(lesion, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(lesion, cv2.COLOR_BGR2GRAY)
    
    # A - Asymmetry
    height, width = lesion.shape[:2]
    left = lesion[:, :width//2]
    right = cv2.flip(lesion[:, width//2:], 1)
    min_width = min(left.shape[1], right.shape[1])
    left = left[:, :min_width]
    right = right[:, :min_width]
    asymmetry_score = np.mean(np.abs(left.astype(float) - right.astype(float)))
    
    # B - Border
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    border_irregularity = 0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(largest, True)
        area = cv2.contourArea(largest)
        if area > 0:
            border_irregularity = (perimeter ** 2) / (4 * np.pi * area)
    
    # C - Color
    unique_colors = len(np.unique(hsv[:,:,0].reshape(-1)))
    color_variance = np.var(hsv[:,:,0])
    
    # D - Diameter
    diameter = max(x2 - x1, y2 - y1)
    
    return {
        'asymmetry': asymmetry_score,
        'border': border_irregularity,
        'colors': unique_colors,
        'variance': color_variance,
        'diameter': diameter
    }

def process_image(image, model):
    """Process image and return results"""
    # Convert PIL to OpenCV
    img_array = np.array(image)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Detect
    results = model(img_cv, conf=0.15, verbose=False)
    
    detections = []
    
    if len(results[0].boxes) > 0:
        for box in results[0].boxes:
            bbox = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = model.names[cls]
            
            # Analyze
            abcde = analyze_lesion_abcde(img_cv, bbox)
            
            # Draw on image
            x1, y1, x2, y2 = map(int, bbox)
            colors = {'mel': (0,0,255), 'nv': (0,255,0), 'bcc': (0,165,255), 'bkl': (255,0,0)}
            color = colors.get(class_name, (255,255,255))
            
            cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, 3)
            label = f"{class_name.upper()} {conf:.2f}"
            cv2.putText(img_cv, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            detections.append({
                'class': class_name,
                'confidence': conf,
                'abcde': abcde,
                'bbox': bbox
            })
    
    # Convert back to PIL
    result_image = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    
    return result_image, detections

# Main app
def main():
    # Header
    st.title("🔬 AI Skin Lesion Detection System")
    st.markdown("### YOLO + OpenCV ABCDE Criteria Analysis")
    
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.info("""
        This system uses:
        - **YOLOv8** for lesion detection
        - **OpenCV** for ABCDE analysis
        
        **Classes:**
        - 🔴 MEL - Melanoma
        - 🟢 NV - Benign Nevus
        - 🟠 BCC - Basal Cell Carcinoma
        - 🔵 BKL - Benign Keratosis
        """)
        
        st.header("📊 Model Performance")
        st.metric("mAP50", "69.8%")
        st.metric("Precision", "68.1%")
        st.metric("Recall", "72.2%")
        
        st.header("⚠️ Known Limitations")
        st.warning("""
        - Trained on 400 images (small dataset)
        - Best accuracy on dermoscopic images
        - May confuse similar lesion types
        - Educational demonstration only
        """)
        
        st.markdown("---")
        st.error("⚠️ **Educational Use Only**\n\nNot a diagnostic tool. Consult medical professionals.")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a dermoscopic image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a skin lesion image for analysis"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image', use_container_width=True)
    
    with col2:
        st.header("🔍 Detection Results")
        
        if uploaded_file is not None:
            with st.spinner('🤖 Analyzing image...'):
                # Load model
                model = load_model()
                
                # Process
                result_img, detections = process_image(image, model)
                
                if len(detections) == 0:
                    st.warning("❌ No lesions detected in image")
                else:
                    st.success(f"✅ Found {len(detections)} lesion(s)")
                    st.image(result_img, caption='Detection Result', use_container_width=True)
        else:
            st.info("👆 Upload an image to start analysis")
    
    # Detailed results
    if uploaded_file is not None and len(detections) > 0:
        st.markdown("---")
        st.header("📋 Detailed Analysis")
        
        class_names = {
            'mel': 'Melanoma (Malignant)',
            'nv': 'Benign Nevus (Mole)',
            'bcc': 'Basal Cell Carcinoma (Malignant)',
            'bkl': 'Benign Keratosis (Benign)'
        }
        
        for i, det in enumerate(detections):
            with st.expander(f"🔬 Lesion #{i+1}: {class_names.get(det['class'], det['class'])}", expanded=True):
                col_a, col_b = st.columns(2)
                
                with col_a:
                    st.metric("Classification", class_names.get(det['class'], det['class']))
                    st.metric("Confidence", f"{det['confidence']*100:.1f}%")
                
                with col_b:
                    st.markdown("**ABCDE Analysis:**")
                    if det['abcde']:
                        st.write(f"**A** - Asymmetry: `{det['abcde']['asymmetry']:.2f}`")
                        st.write(f"**B** - Border Irregularity: `{det['abcde']['border']:.2f}`")
                        st.write(f"**C** - Color Variation: `{det['abcde']['colors']} unique hues`")
                        st.write(f"**C** - Color Variance: `{det['abcde']['variance']:.2f}`")
                        st.write(f"**D** - Diameter: `{det['abcde']['diameter']} pixels`")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center'>
        <p>Built with YOLOv8 + OpenCV | Educational Project</p>
        <p>👤 <b>Likhitha Gandham</b> | 
        <a href='https://github.com/Likhithagandham/Skin-lesion-detection'>GitHub Repository</a></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
