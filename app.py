import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

# Page configuration
st.set_page_config(
    page_title="Handwritten Text Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-size: 1.2rem;
        padding: 0.5rem;
        border-radius: 10px;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Configuration
IMAGE_SIZE = (128, 32)
max_len = 19

# Character vocabulary
characters = ['!', '"', '#', "'", '(', ')', '*', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']

@st.cache_resource
def load_model():
    """Load the model once and cache it"""
    char_to_num = tf.keras.layers.StringLookup(vocabulary=list(characters), mask_token=None)
    num_to_char = tf.keras.layers.StringLookup(
        vocabulary=char_to_num.get_vocabulary(), 
        mask_token=None, 
        invert=True
    )
    model = tf.keras.models.load_model('CSA1-HTR_Model.h5', compile=False)
    return model, char_to_num, num_to_char

def distortion_free_resize(image, img_size):
    """Resize image while preserving aspect ratio"""
    w, h = img_size
    image = tf.image.resize(image, size=(h, w), preserve_aspect_ratio=True)
    
    pad_height = h - tf.shape(image)[0]
    pad_width = w - tf.shape(image)[1]
    
    if pad_height % 2 != 0:
        height = pad_height // 2
        pad_height_top = height + 1
        pad_height_bottom = height
    else:
        pad_height_top = pad_height_bottom = pad_height // 2
    
    if pad_width % 2 != 0:
        width = pad_width // 2
        pad_width_left = width + 1
        pad_width_right = width
    else:
        pad_width_left = pad_width_right = pad_width // 2
    
    image = tf.pad(
        image,
        paddings=[
            [pad_height_top, pad_height_bottom],
            [pad_width_left, pad_width_right],
            [0, 0],
        ],
    )
    
    image = tf.transpose(image, perm=[1, 0, 2])
    image = tf.image.flip_left_right(image)
    return image

def preprocess_image(image):
    """Preprocess the input image"""
    # Convert to numpy array if PIL Image
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Convert to grayscale
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Add channel dimension
    image = np.expand_dims(image, axis=-1)
    
    # Convert to tensor
    image = tf.convert_to_tensor(image, dtype=tf.float32)
    
    # Resize
    image = distortion_free_resize(image, IMAGE_SIZE)
    
    # Normalize
    image = tf.cast(image, tf.float32) / 255.0
    
    return image

def decode_prediction(pred, num_to_char):
    """Decode the model prediction to text"""
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    results = tf.keras.backend.ctc_decode(
        pred, input_length=input_len, greedy=True
    )[0][0][:, :max_len]
    
    output_text = []
    for res in results:
        res = tf.gather(res, tf.where(tf.math.not_equal(res, -1)))
        res = tf.strings.reduce_join(num_to_char(res)).numpy().decode("utf-8")
        output_text.append(res)
    
    return output_text[0] if output_text else ""

def predict_text(image, model, num_to_char):
    """Main prediction function"""
    try:
        # Preprocess
        processed_image = preprocess_image(image)
        processed_image = tf.expand_dims(processed_image, axis=0)
        
        # Predict
        prediction = model.predict(processed_image, verbose=0)
        
        # Decode
        predicted_text = decode_prediction(prediction, num_to_char)
        
        return predicted_text if predicted_text else "No text detected"
    
    except Exception as e:
        return f"Error: {str(e)}"

# Main App
def main():
    # Header
    st.markdown('<h1 class="main-header">✍️ Handwritten Text Recognition</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    with st.spinner("Loading AI model..."):
        model, char_to_num, num_to_char = load_model()
    
    # Sidebar
    with st.sidebar:
        st.header("📋 About")
        st.write("""
        This application uses a deep learning model (CRNN) trained on the IAM Handwriting Database 
        to recognize handwritten text from images.
        """)
        
        st.header("🎯 Model Details")
        st.info("""
        - **Architecture**: Convolutional Recurrent Neural Network (CRNN)
        - **Dataset**: IAM Handwriting Database
        - **Input Size**: 128x32 pixels
        - **Characters**: Letters, numbers, and common punctuation
        """)
        
        st.header("💡 Tips for Best Results")
        st.write("""
        ✅ Use clear, high-contrast images  
        ✅ Single line of text works best  
        ✅ Black text on white background  
        ✅ Avoid heavily skewed text  
        ✅ Ensure good lighting  
        """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image with handwritten text",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a clear image of handwritten text"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Predict button
            if st.button("🔍 Recognize Text", type="primary"):
                with st.spinner("Analyzing handwriting..."):
                    prediction = predict_text(image, model, num_to_char)
                    st.session_state['prediction'] = prediction
    
    with col2:
        st.subheader("📝 Recognition Result")
        
        if 'prediction' in st.session_state:
            st.markdown(
                f'<div class="prediction-box">"{st.session_state["prediction"]}"</div>',
                unsafe_allow_html=True
            )
            
            # Copy button
            st.code(st.session_state['prediction'], language=None)
            
            # Download result
            st.download_button(
                label="📥 Download Result as Text",
                data=st.session_state['prediction'],
                file_name="recognized_text.txt",
                mime="text/plain"
            )
        else:
            st.info("👆 Upload an image and click 'Recognize Text' to see results")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>Built with TensorFlow and Streamlit | Trained on IAM Database</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()