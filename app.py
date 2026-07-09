import os
import gdown
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------------------------
# Page Settings
# ---------------------------------
st.set_page_config(
    page_title="Eye Disease Detection",
    page_icon="👁",
    layout="centered"
)

# ---------------------------------
# Load Model
# ---------------------------------
import os
import gdown
import tensorflow as tf
import streamlit as st

MODEL_PATH = "Eye_Disease_CNN.keras"

FILE_ID = "1vr2KPuIxKhrXcbXo-wMLcxqnezX228lC"

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)

    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ---------------------------------
# Class Labels
# ---------------------------------
class_names = [
    "Bulging_Eyes",
    "Cataracts",
    "Crossed_Eyes",
    "Glaucoma",
    "Uveitis"
]

# ---------------------------------
# Header
# ---------------------------------
st.title("👁 Eye Disease Detection")
st.write("Upload an eye image to predict the disease.")

# ---------------------------------
# Upload Image
# ---------------------------------
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg","jpeg","png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    image = image.resize((224,224))

    img_array = np.array(image)

    img_array = img_array/255.0

    img_array = np.expand_dims(img_array, axis=0)

    if st.button("Predict"):

        prediction = model.predict(img_array)

        predicted_index = np.argmax(prediction)

        confidence = np.max(prediction)*100

        st.success(
            f"Prediction : {class_names[predicted_index]}"
        )

        st.info(
            f"Confidence : {confidence:.2f}%"
        )

        st.subheader("Prediction Scores")

        scores = prediction[0]

        for i in range(len(class_names)):
            st.write(
                f"{class_names[i]} : {scores[i]*100:.2f}%"
            )

        st.bar_chart(scores)
