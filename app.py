import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Shape Classification",
    page_icon="🔺",
    layout="wide"
)

# ---------------- Custom CSS ----------------
st.markdown("""
<style>

.stApp{
background: linear-gradient(to right,#E3F2FD,#FCE4EC,#E8F5E9);
}

.main-title{
text-align:center;
font-size:45px;
font-weight:bold;
color:#0D47A1;
}

.sub-title{
text-align:center;
font-size:20px;
color:#424242;
}

.prediction-box{
background:#E8F5E9;
padding:20px;
border-radius:15px;
font-size:28px;
font-weight:bold;
text-align:center;
color:#1B5E20;
}

.conf-box{
background:#FFF3E0;
padding:15px;
border-radius:15px;
font-size:22px;
text-align:center;
color:#E65100;
}

.footer{
text-align:center;
font-size:16px;
color:gray;
margin-top:30px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- Load Model ----------------
model = tf.keras.models.load_model("shape_classifier.keras")

# Change according to your dataset
class_names = ['circle', 'square', 'triangle']

# ---------------- Header ----------------
st.markdown("<h1 class='main-title'>🔺 Shape Classification using CNN</h1>", unsafe_allow_html=True)

st.markdown("<p class='sub-title'>Deep Learning Image Classification Project</p>", unsafe_allow_html=True)

st.divider()

col1, col2 = st.columns([1,1])

with col1:

    uploaded_file = st.file_uploader(
        "📤 Upload Shape Image",
        type=["jpg","jpeg","png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        st.image(image, caption="Uploaded Image", use_container_width=True)

with col2:

    if uploaded_file:

        img = image.resize((128,128))
        img = np.array(img)

        if len(img.shape)==2:
            img=np.stack((img,)*3,axis=-1)

        if img.shape[-1]==4:
            img=img[:,:,:3]

        img=img/255.0
        img=np.expand_dims(img,axis=0)

        prediction=model.predict(img)

        index=np.argmax(prediction)

        confidence=float(np.max(prediction))*100

        st.markdown(
            f"<div class='prediction-box'>Prediction : {class_names[index]}</div>",
            unsafe_allow_html=True
        )

        st.progress(confidence/100)

        st.markdown(
            f"<div class='conf-box'>Confidence : {confidence:.2f}%</div>",
            unsafe_allow_html=True
        )

st.divider()

st.markdown("""
### 📌 Model Information

- ✅ Deep Learning (CNN)
- ✅ TensorFlow / Keras
- ✅ Image Size : 128 × 128
- ✅ Optimizer : Adam
- ✅ Accuracy : 96%
""")

st.markdown(
    "<p class='footer'>Developed using ❤️ TensorFlow • Streamlit • Python</p>",
    unsafe_allow_html=True
)