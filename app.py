import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Traffic Sign AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a 0%,
        #111827 50%,
        #1e293b 100%
    );
}

.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #cbd5e1;
    margin-bottom: 30px;
}

.card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 18px;
    padding: 25px;
    margin-bottom: 20px;
}

.prediction {
    text-align: center;
    padding: 30px;
    border-radius: 18px;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
}

.prediction-title {
    font-size: 16px;
    color: #94a3b8;
}

.prediction-name {
    font-size: 30px;
    font-weight: 800;
    margin: 10px 0;
}

.confidence {
    font-size: 42px;
    font-weight: 800;
}

.small-text {
    color: #94a3b8;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL
# =========================================================

MODEL_PATH = "models/best_traffic_sign_cnn_v2.keras"
IMG_SIZE = (64, 64)


@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH
    )


model = load_model()


# =========================================================
# CLASS NAMES
# =========================================================

class_names = {
    0: "Speed limit 20 km/h",
    1: "Speed limit 30 km/h",
    2: "Speed limit 50 km/h",
    3: "Speed limit 60 km/h",
    4: "Speed limit 70 km/h",
    5: "Speed limit 80 km/h",
    6: "End of speed limit 80 km/h",
    7: "Speed limit 100 km/h",
    8: "Speed limit 120 km/h",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons"
}


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_image(image):

    image = image.convert("RGB")

    resized = image.resize(IMG_SIZE)

    image_array = np.array(
        resized
    ).astype("float32") / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    top_indices = np.argsort(
        predictions
    )[-3:][::-1]

    predicted_class = top_indices[0]

    confidence = predictions[
        predicted_class
    ]

    return (
        predictions,
        top_indices,
        predicted_class,
        confidence
    )


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🚦 Traffic Sign AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Advanced Deep Learning Based Traffic Sign Recognition System'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("⚙️ Model Information")

    st.write("**Model:** Improved CNN V2")
    st.write("**Dataset:** GTSRB")
    st.write("**Classes:** 43")
    st.write("**Input Size:** 64 × 64")
    st.write("**Framework:** TensorFlow")
    st.write("**Application:** Streamlit")

    st.divider()

    st.subheader("🧠 Pipeline")

    st.write("""
    Image Upload  
    ↓  
    Resize 64×64  
    ↓  
    Normalize  
    ↓  
    CNN V2  
    ↓  
    43-Class Prediction
    """)

    st.divider()

    st.caption(
        "Traffic Sign Recognition Project"
    )


# =========================================================
# UPLOAD SECTION
# =========================================================

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📤 Upload Traffic Sign")

uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG or PNG image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# PREDICTION
# =========================================================

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    col1, col2 = st.columns(
        [1, 1],
        gap="large"
    )

    # -----------------------------------------------------
    # IMAGE
    # -----------------------------------------------------

    with col1:

        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )

        st.subheader("🖼️ Uploaded Image")

        st.image(
            image,
            width="stretch"
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    with col2:

        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )

        st.subheader("🤖 AI Prediction")

        if st.button(
            "🔍 Analyze Traffic Sign",
            type="primary",
            use_container_width=True
        ):

            (
                predictions,
                top_indices,
                predicted_class,
                confidence
            ) = predict_image(image)

            # Save prediction
            st.session_state["prediction"] = (
                predictions,
                top_indices,
                predicted_class,
                confidence
            )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )


# =========================================================
# RESULTS
# =========================================================

if "prediction" in st.session_state:

    (
        predictions,
        top_indices,
        predicted_class,
        confidence
    ) = st.session_state["prediction"]


    st.divider()

    st.subheader("🎯 Prediction Result")


    # =====================================================
    # MAIN RESULT CARD
    # =====================================================

    st.markdown(
        '<div class="prediction">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="prediction-title">'
        'PREDICTED TRAFFIC SIGN'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="prediction-name">'
        f'{class_names[predicted_class]}'
        f'</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="confidence">'f'{confidence * 100:.2f}%'
        f'</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="small-text">'
        'Model Confidence'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )


    # =====================================================
    # CONFIDENCE STATUS
    # =====================================================

    if confidence >= 0.90:

        st.success(
            "🟢 Very High Confidence"
        )

    elif confidence >= 0.70:

        st.info(
            "🟡 Moderate Confidence"
        )

    else:

        st.warning(
            "🔴 Low Confidence — "
            "Try a clearer traffic sign image."
        )


    # =====================================================
    # TOP 3
    # =====================================================

    st.subheader("🏆 Top 3 Predictions")

    for rank, class_id in enumerate(
        top_indices,
        start=1
    ):

        score = predictions[
            class_id
        ]

        col1, col2 = st.columns(
            [3, 1]
        )

        with col1:

            st.write(
                f"**{rank}. "
                f"{class_names[class_id]}**"
            )

            st.progress(
                float(score)
            )

        with col2:

            st.write(
                f"**{score * 100:.2f}%**"
            )


    # =====================================================
    # DETAILS
    # =====================================================

    st.divider()

    st.subheader("📊 Prediction Details")

    result_data = []

    for rank, class_id in enumerate(
        top_indices,
        start=1
    ):

        result_data.append({

            "Rank": rank,

            "Class ID": int(
                class_id
            ),

            "Traffic Sign":
                class_names[class_id],

            "Confidence":
                f"{predictions[class_id] * 100:.2f}%"
        })


    result_df = pd.DataFrame(
        result_data
    )

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# ABOUT SECTION
# =========================================================

st.divider()

with st.expander(
    "ℹ️ About this Project"
):

    st.write("""
    This Traffic Sign Recognition system uses
    a Convolutional Neural Network trained on
    the German Traffic Sign Recognition Benchmark
    (GTSRB) dataset.

    The model recognizes 43 different traffic
    sign categories.

    The application performs:

    • Image preprocessing
    • CNN-based classification
    • Confidence estimation
    • Top-3 prediction analysis
    • Real-time image prediction
    """)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "🚦 Traffic Sign AI • Built with Python, TensorFlow & Streamlit"
)