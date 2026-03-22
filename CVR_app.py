import PIL.Image as Image
import gradio as gr
import joblib
import numpy as np
import cv2
from skimage.feature import hog, local_binary_pattern
from skimage.color import rgb2hsv
import pillow_heif
pillow_heif.register_heif_opener()

print("Loading model...")
data = joblib.load('models/lgb_model.pkl')
model = data['model']
label_encoder = data['label_encoder']

CLASS_NAMES = label_encoder.classes_.tolist()
print(f"Classes: {CLASS_NAMES}")
    
def get_features(img):
    """HOG + Color + LBP"""
    features = []
    img_resized = cv2.resize(img, (128, 128))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
    
    # HOG
    hog_feat = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2), visualize=False)
    features.append(hog_feat)
    
    # RGB histogram
    for i in range(3):
        hist, _ = np.histogram(img_resized[:,:,i], bins=32, range=(0, 256))
        hist = hist / (hist.sum() + 1e-7)
        features.append(hist)
    
    # HSV histogram
    hsv = rgb2hsv(img_resized)
    h_hist, _ = np.histogram(hsv[:,:,0], bins=32, range=(0, 1))
    h_hist = h_hist / (h_hist.sum() + 1e-7)
    features.append(h_hist)
    
    # LBP
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    n_bins = int(lbp.max() + 1)
    lbp_hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins))
    lbp_hist = lbp_hist / (lbp_hist.sum() + 1e-7)
    features.append(lbp_hist)
    
    return np.concatenate(features).reshape(1, -1)

def predict(image):
    """
    Gradio predict function
    image: numpy array (H, W, 3) RGB
    """
    if image is None:
        return "Please upload an image."
    
    features = get_features(image)
    
    pred_idx = model.predict(features)[0]
    pred_class = label_encoder.inverse_transform([pred_idx])[0]
    
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(features)[0]
        confidence = probs[pred_idx]
        return f"Prediction: {pred_class} <br> Confidence: {confidence:.2%}"
    else:
        return f"Prediction: {pred_class}"
    
def main():
    with gr.Blocks() as demo:
        gr.Markdown("# 🌿 Campus Vegetation Recognition")
        gr.Markdown(f"**{len(CLASS_NAMES)} classes:** {', '.join(CLASS_NAMES)}")
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📷 Input")
                
                file_input = gr.File(
                    label="Upload photo (JPG/PNG/HEIC)",
                    file_types=["image"],
                    type="filepath"
                )
                
                image_display = gr.Image(
                    label="Preview (auto-converted)",
                    type="numpy"
                )
                
                identify_btn = gr.Button("🔍 Identify", variant="primary")
            
            with gr.Column():
                gr.Markdown("### 📝 Result")
                output_md = gr.Markdown("Waiting for input...")
        
        def load_and_display(file_path):
            if file_path is None:
                return None
            img = Image.open(file_path).convert('RGB')
            return np.array(img)
        
        file_input.change(
            fn=load_and_display,
            inputs=file_input,
            outputs=image_display
        )
        
        identify_btn.click(
            fn=predict,
            inputs=image_display,
            outputs=output_md
        )
    
    demo.launch(server_name="0.0.0.0", server_port=7860)

if __name__ == '__main__':
    main()