
import os
import io
import hashlib
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from ultralytics import YOLO


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Tomato Disease Detection System",
    page_icon="🍅",
    layout="centered"
)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")

# Strict temporary threshold.
# A score of 53.1% will be rejected.
VALIDATION_THRESHOLD = 0.90

ROOT_CONFIDENCE_THRESHOLD = 0.25


# =========================================================
# MODEL CLASSES
# =========================================================

LEAF_CLASSES = [
    "Bacterial Spot",
    "Early Blight",
    "Healthy",
    "Late Blight",
    "Leaf Miner Damage",
    "Leaf Mold",
    "Powdery Mildew",
    "Septoria Leaf Spot",
    "Spider Mites",
    "Target Spot",
    "Tomato Mosaic Virus",
    "Tomato Yellow Leaf Curl Virus",
    "Whitefly Damage"
]

FRUIT_CLASSES = [
    "Anthracnose",
    "Blossom_end_rot",
    "Cracking",
    "Early_Blight",
    "Fruitworm",
    "Healthy",
    "Late_Blight",
    "Mold"
]

ROOT_CLASSES = {
    0: "fusarium_crown_rot",
    1: "fusarium_wilt",
    2: "healthy_root",
    3: "phytophthora_rot",
    4: "pythium_root_rot",
    5: "rhizoctonia_rot",
    6: "root_knot_nematode",
    7: "unknown",
    8: "verticillium_wilt"
}


# =========================================================
# LANGUAGE TEXT
# =========================================================

TEXT = {
    "English": {
        "subtitle": "AI-powered tomato plant disease detection system",
        "upload": "Upload Image",
        "camera": "Camera",
        "select_image": "Select a tomato plant image",
        "validate": "Validate Image",
        "valid": "Tomato plant image accepted.",
        "invalid": "This is a non-tomato image, please upload correct image.",
        "part": "Which part of the tomato plant is shown in this image?",
        "leaf": "Leaf",
        "fruit": "Fruit",
        "stem": "Stem",
        "root": "Root",
        "detect": "Detect Disease",
        "unavailable": "Stem detection is unavailable because no Stem model has been trained.",
        "result": "Detection Result",
        "disease": "Disease Name",
        "confidence": "Confidence Score",
        "reason": "Why does this disease occur?",
        "validating": "Validating image...",
        "analysing": "Analysing image...",
        "new_image": "Choose Another Image",
        "back": "Back",
        "error": "An error occurred",
        "no_root": "No root disease was detected. Please try a clearer root image.",
        "not_available": "Disease information is not available.",
        "footer": "Academic AI Project | Tomato Disease Detection System"
    },

    "اردو": {
        "subtitle": "مصنوعی ذہانت کے ذریعے ٹماٹر کی بیماریوں کی شناخت",
        "upload": "تصویر اپ لوڈ کریں",
        "camera": "کیمرہ",
        "select_image": "ٹماٹر کے پودے کی تصویر منتخب کریں",
        "validate": "تصویر کی تصدیق کریں",
        "valid": "ٹماٹر کے پودے کی تصویر قبول ہوگئی۔",
        "invalid": "یہ ٹماٹر کے پودے کی تصویر نہیں ہے، براہِ کرم درست تصویر اپ لوڈ کریں۔",
        "part": "تصویر میں ٹماٹر کے پودے کا کون سا حصہ ہے؟",
        "leaf": "پتا",
        "fruit": "پھل",
        "stem": "تنا",
        "root": "جڑ",
        "detect": "بیماری کی شناخت کریں",
        "unavailable": "تنے کی شناخت دستیاب نہیں کیونکہ اس کے لیے ماڈل تربیت یافتہ نہیں۔",
        "result": "شناخت کا نتیجہ",
        "disease": "بیماری کا نام",
        "confidence": "اعتماد کا اسکور",
        "reason": "یہ بیماری کیوں پیدا ہوتی ہے؟",
        "validating": "تصویر کی تصدیق کی جا رہی ہے...",
        "analysing": "تصویر کا تجزیہ کیا جا رہا ہے...",
        "new_image": "نئی تصویر منتخب کریں",
        "back": "واپس",
        "error": "خرابی پیش آگئی",
        "no_root": "جڑ کی کوئی بیماری شناخت نہیں ہوئی۔ براہِ کرم زیادہ واضح تصویر آزمائیں۔",
        "not_available": "اس بیماری کی وجہ سے متعلق معلومات دستیاب نہیں۔",
        "footer": "تعلیمی مصنوعی ذہانت کا منصوبہ | ٹماٹر کی بیماریوں کی شناخت"
    }
}


# =========================================================
# DISEASE DISPLAY NAMES
# =========================================================

DISPLAY_NAMES = {
    "Blossom_end_rot": (
        "Blossom-end Rot",
        "پھول والے سرے کا سڑاؤ"
    ),
    "Early_Blight": (
        "Early Blight",
        "ابتدائی جھلساؤ"
    ),
    "Late_Blight": (
        "Late Blight",
        "پچھیتی جھلساؤ"
    ),
    "fusarium_crown_rot": (
        "Fusarium Crown Rot",
        "فیوزیریم سے نچلے تنے کا سڑاؤ"
    ),
    "fusarium_wilt": (
        "Fusarium Wilt",
        "فیوزیریم سے مرجھاؤ"
    ),
    "healthy_root": (
        "Healthy Root",
        "صحت مند جڑ"
    ),
    "phytophthora_rot": (
        "Phytophthora Root Rot",
        "فائٹوفتھورا سے جڑوں کا سڑاؤ"
    ),
    "pythium_root_rot": (
        "Pythium Root Rot",
        "پائتھیم سے جڑوں کا سڑاؤ"
    ),
    "rhizoctonia_rot": (
        "Rhizoctonia Rot",
        "رائزوکٹونیا سے جڑوں کا سڑاؤ"
    ),
    "root_knot_nematode": (
        "Root-knot Nematode",
        "جڑوں میں گانٹھ پیدا کرنے والا نیماٹوڈ"
    ),
    "verticillium_wilt": (
        "Verticillium Wilt",
        "ورٹیسیلیم سے مرجھاؤ"
    ),
    "Tomato Yellow Leaf Curl Virus": (
        "Tomato Yellow Leaf Curl Virus",
        "ٹماٹر کے پتوں کے مڑنے کا وائرس"
    ),
    "Tomato Mosaic Virus": (
        "Tomato Mosaic Virus",
        "ٹماٹر موزیک وائرس"
    ),
    "Septoria Leaf Spot": (
        "Septoria Leaf Spot",
        "سیپٹوریا پتوں کے دھبے"
    ),
    "Leaf Miner Damage": (
        "Leaf Miner Damage",
        "پتوں میں سرنگ بنانے والے کیڑے کا نقصان"
    ),
    "Whitefly Damage": (
        "Whitefly Damage",
        "سفید مکھی کا نقصان"
    ),
    "Spider Mites": (
        "Spider Mite Damage",
        "مائٹس کا نقصان"
    )
}


# =========================================================
# DISEASE REASONS
# =========================================================

REASONS = {
    "Bacterial Spot": (
        "Bacterial infection causing dark spots on leaves.",
        "بیکٹیریا کا انفیکشن پتوں پر سیاہ دھبے پیدا کرتا ہے۔"
    ),
    "Early Blight": (
        "Fungal infection favoured by warm and humid conditions.",
        "گرم اور مرطوب موسم میں فنگس کا انفیکشن اس بیماری کا سبب بنتا ہے۔"
    ),
    "Healthy": (
        "The model did not identify symptoms of the trained diseases.",
        "ماڈل نے تربیت یافتہ بیماریوں کی علامات شناخت نہیں کیں۔"
    ),
    "Late Blight": (
        "A pathogen infection favoured by cool and wet conditions.",
        "ٹھنڈا اور نم موسم اس بیماری کے پھیلاؤ میں مدد دیتا ہے۔"
    ),
    "Leaf Miner Damage": (
        "Insect larvae create tunnels inside leaf tissue.",
        "کیڑے کی سنڈیاں پتوں کے اندر سرنگیں بناتی ہیں۔"
    ),
    "Leaf Mold": (
        "High humidity and poor air circulation encourage fungal growth.",
        "زیادہ نمی اور ہوا کی کم آمدورفت فنگس کو بڑھاتی ہے۔"
    ),
    "Powdery Mildew": (
        "Fungal infection favoured by suitable humidity and crop conditions.",
        "موزوں نمی اور فصل کے حالات میں فنگس کا انفیکشن ہوتا ہے۔"
    ),
    "Septoria Leaf Spot": (
        "Fungal spores spread through splashing water and infected debris.",
        "فنگس کے ذرات پانی کے چھینٹوں اور متاثرہ باقیات سے پھیلتے ہیں۔"
    ),
    "Spider Mites": (
        "Hot and dry conditions can favour mite outbreaks.",
        "گرم اور خشک موسم میں مائٹس کی تعداد بڑھ سکتی ہے۔"
    ),
    "Target Spot": (
        "Fungal infection and favourable moisture conditions.",
        "فنگس کا انفیکشن اور نمی والے موزوں حالات اس بیماری کا سبب بنتے ہیں۔"
    ),
    "Tomato Mosaic Virus": (
        "The virus spreads through infected plant material and contaminated tools.",
        "یہ وائرس متاثرہ پودوں اور آلودہ اوزاروں کے ذریعے پھیل سکتا ہے۔"
    ),
    "Tomato Yellow Leaf Curl Virus": (
        "The virus is mainly transmitted by whiteflies.",
        "یہ وائرس زیادہ تر سفید مکھی کے ذریعے منتقل ہوتا ہے۔"
    ),
    "Whitefly Damage": (
        "Whiteflies feed on plant sap and may transmit viruses.",
        "سفید مکھی پودے کا رس چوستی ہے اور وائرس بھی منتقل کر سکتی ہے۔"
    ),
    "Anthracnose": (
        "Fungal infection affecting tomato fruit.",
        "فنگس کا انفیکشن ٹماٹر کے پھل کو متاثر کرتا ہے۔"
    ),
    "Blossom_end_rot": (
        "Irregular water supply and calcium transport problems.",
        "پانی کی کمی بیشی اور کیلشیم کی ترسیل میں مسئلہ اس کا سبب بن سکتا ہے۔"
    ),
    "Cracking": (
        "Rapid fruit growth and sudden changes in water availability.",
        "پھل کی تیز بڑھوتری اور پانی کی مقدار میں اچانک تبدیلی سے دراڑیں پڑ سکتی ہیں۔"
    ),
    "Early_Blight": (
        "Fungal infection causing dark lesions and fruit damage.",
        "فنگس کا انفیکشن پھل پر گہرے دھبے اور نقصان پیدا کرتا ہے۔"
    ),
    "Fruitworm": (
        "Fruit-feeding insect larvae damage tomato tissue.",
        "کیڑے کی سنڈیاں ٹماٹر کے پھل کو نقصان پہنچاتی ہیں۔"
    ),
    "Late_Blight": (
        "Pathogen infection favoured by wet conditions.",
        "نم حالات میں بیماری پیدا کرنے والے جرثومے کا پھیلاؤ ہوتا ہے۔"
    ),
    "Mold": (
        "Possible fungal or storage-related decay.",
        "فنگس یا ذخیرہ کرنے سے متعلق خرابی پھل کو خراب کر سکتی ہے۔"
    ),
    "fusarium_crown_rot": (
        "Soil-borne Fusarium fungus.",
        "مٹی میں موجود فیوزیریم فنگس اس بیماری کا سبب بنتی ہے۔"
    ),
    "fusarium_wilt": (
        "Soil-borne Fusarium infection.",
        "مٹی میں موجود فیوزیریم فنگس پودے کو مرجھا سکتی ہے۔"
    ),
    "healthy_root": (
        "The model detected the healthy-root category.",
        "ماڈل نے جڑ کو صحت مند قرار دیا ہے۔"
    ),
    "phytophthora_rot": (
        "Wet soil and Phytophthora infection.",
        "گیلی مٹی اور فائٹوفتھورا کا انفیکشن جڑوں کو متاثر کرتا ہے۔"
    ),
    "pythium_root_rot": (
        "Pythium infection and excessive moisture.",
        "پائتھیم کا انفیکشن اور ضرورت سے زیادہ نمی جڑوں کو متاثر کرتی ہے۔"
    ),
    "rhizoctonia_rot": (
        "Rhizoctonia fungus in soil.",
        "مٹی میں موجود رائزوکٹونیا فنگس جڑوں کو نقصان پہنچاتی ہے۔"
    ),
    "root_knot_nematode": (
        "Root-knot nematode infestation.",
        "روٹ ناٹ نیماٹوڈ کا حملہ جڑوں پر گانٹھیں بناتا ہے۔"
    ),
    "unknown": (
        "The root model could not identify a specific disease.",
        "جڑ کا ماڈل کسی مخصوص بیماری کی شناخت نہیں کر سکا۔"
    ),
    "verticillium_wilt": (
        "Verticillium fungus in soil.",
        "مٹی میں موجود ورٹیسیلیم فنگس پودے کو مرجھا سکتی ہے۔"
    )
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def display_name(name, language):
    english, urdu = DISPLAY_NAMES.get(
        name,
        (name.replace("_", " "), name.replace("_", " "))
    )

    return english if language == "English" else urdu


def get_reason(name, language):
    if name not in REASONS:
        return TEXT[language]["not_available"]

    reason = REASONS[name]

    return reason[0] if language == "English" else reason[1]


def reset_application():
    keys = [
        "stage",
        "input_mode",
        "image_bytes",
        "image_hash",
        "validation_done",
        "validation_score",
        "selected_part",
        "prediction",
        "confidence",
        "prediction_part",
        "upload_version",
        "camera_version"
    ]

    for key in keys:
        st.session_state.pop(key, None)

    st.session_state["stage"] = "upload"
    st.session_state["upload_version"] = 0
    st.session_state["camera_version"] = 0


def get_image():
    return Image.open(
        io.BytesIO(st.session_state["image_bytes"])
    ).convert("RGB")


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    validator = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "binary_validator_best.keras")
    )

    leaf = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "tomato_mobilenetv2_phase1_final.keras")
    )

    fruit = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "fruit_best_model.keras")
    )

    root = YOLO(
        os.path.join(MODEL_DIR, "root_best.pt")
    )

    return validator, leaf, fruit, root


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def prepare_image(image):

    return np.asarray(
        image.convert("RGB").resize((224, 224)),
        dtype=np.float32
    )


# =========================================================
# TOMATO IMAGE VALIDATION
# =========================================================

def validate_tomato(image, validator):

    arr = prepare_image(image)

    arr = preprocess_input(arr.copy())

    arr = np.expand_dims(arr, axis=0)

    prediction = validator.predict(
        arr,
        verbose=0
    )

    score = float(
        np.asarray(prediction).reshape(-1)[0]
    )

    if not np.isfinite(score) or score < 0 or score > 1:
        raise ValueError("Invalid validator prediction score.")

    # IMPORTANT:
    # Images below 90% are rejected.
    # A 53.1% image cannot pass this condition.

    valid = score >= VALIDATION_THRESHOLD

    return score, valid


# =========================================================
# LEAF AND FRUIT CLASSIFICATION
# =========================================================

def classify_image(image, model, classes, use_preprocessing):

    arr = prepare_image(image)

    if use_preprocessing:
        arr = preprocess_input(arr.copy())

    arr = np.expand_dims(arr, axis=0)

    prediction = model.predict(
        arr,
        verbose=0
    )[0]

    if len(prediction) != len(classes):
        raise ValueError(
            "Model output does not match the disease classes."
        )

    if not np.all(np.isfinite(prediction)):
        raise ValueError("Invalid classification prediction.")

    index = int(np.argmax(prediction))

    return classes[index], float(prediction[index])


# =========================================================
# INITIAL SESSION STATE
# =========================================================

if "stage" not in st.session_state:
    st.session_state["stage"] = "upload"

if "upload_version" not in st.session_state:
    st.session_state["upload_version"] = 0

if "camera_version" not in st.session_state:
    st.session_state["camera_version"] = 0


# =========================================================
# APPLICATION HEADER
# =========================================================

st.title("🍅 Tomato Disease Detection System")

language = st.selectbox(
    "Language / زبان",
    ["English", "اردو"]
)

t = TEXT[language]

st.write(t["subtitle"])

st.divider()


# =========================================================
# PAGE 1: UPLOAD IMAGE OR CAMERA
# =========================================================

if st.session_state["stage"] == "upload":

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            t["upload"],
            use_container_width=True
        ):
            st.session_state["input_mode"] = "upload"
            st.rerun()

    with col2:
        if st.button(
            t["camera"],
            use_container_width=True
        ):
            st.session_state["input_mode"] = "camera"
            st.rerun()

    input_mode = st.session_state.get("input_mode")

    # Only show the selected input widget.

    if input_mode == "upload":

        uploaded = st.file_uploader(
            t["select_image"],
            type=["jpg", "jpeg", "png"],
            key=f"upload_{st.session_state['upload_version']}"
        )

        if uploaded is not None:

            try:
                image_bytes = uploaded.getvalue()

                image = Image.open(
                    io.BytesIO(image_bytes)
                ).convert("RGB")

                st.session_state["image_bytes"] = image_bytes

                st.session_state["image_hash"] = hashlib.sha256(
                    image_bytes
                ).hexdigest()

                st.session_state["stage"] = "validation"

                st.rerun()

            except Exception as e:
                st.error(f"{t['error']}: {e}")

    elif input_mode == "camera":

        camera_image = st.camera_input(
            t["camera"],
            key=f"camera_{st.session_state['camera_version']}"
        )

        if camera_image is not None:

            try:
                image_bytes = camera_image.getvalue()

                image = Image.open(
                    io.BytesIO(image_bytes)
                ).convert("RGB")

                st.session_state["image_bytes"] = image_bytes

                st.session_state["image_hash"] = hashlib.sha256(
                    image_bytes
                ).hexdigest()

                st.session_state["stage"] = "validation"

                st.rerun()

            except Exception as e:
                st.error(f"{t['error']}: {e}")


# =========================================================
# PAGE 2: IMAGE VALIDATION
# =========================================================

elif st.session_state["stage"] == "validation":

    if "image_bytes" not in st.session_state:
        reset_application()
        st.rerun()

    image = get_image()

    st.image(
        image,
        use_container_width=True
    )

    if st.button(
        t["validate"],
        type="primary",
        use_container_width=True
    ):

        with st.spinner(t["validating"]):

            try:
                validator, _, _, _ = load_models()

                score, valid = validate_tomato(
                    image,
                    validator
                )

                st.session_state["validation_score"] = score
                st.session_state["validation_done"] = bool(valid)

                if valid:
                    st.session_state["stage"] = "part"
                else:
                    st.session_state["stage"] = "rejected"

                st.rerun()

            except Exception as e:
                st.error(f"{t['error']}: {e}")

    if st.button(t["back"]):
        st.session_state["stage"] = "upload"
        st.session_state.pop("input_mode", None)
        st.rerun()


# =========================================================
# PAGE 2B: REJECTED IMAGE
# =========================================================

elif st.session_state["stage"] == "rejected":

    st.error(t["invalid"])

    st.metric(
        "Tomato Validation Score",
        f"{st.session_state['validation_score']:.2%}"
    )

    if st.button(
        t["new_image"],
        type="primary",
        use_container_width=True
    ):
        reset_application()
        st.rerun()


# =========================================================
# PAGE 3: SELECT TOMATO PLANT PART
# =========================================================

elif st.session_state["stage"] == "part":

    image = get_image()

    st.image(
        image,
        use_container_width=True
    )

    st.success(t["valid"])

    st.write(f"**{t['part']}**")

    part_labels = {
        "Leaf": t["leaf"],
        "Fruit": t["fruit"],
        "Stem": t["stem"],
        "Root": t["root"]
    }

    selected_part = st.radio(
        t["part"],
        list(part_labels.keys()),
        horizontal=True,
        format_func=lambda x: part_labels[x],
        label_visibility="collapsed"
    )

    st.session_state["selected_part"] = selected_part

    if selected_part == "Stem":

        st.warning(t["unavailable"])

    else:

        if st.button(
            t["detect"],
            type="primary",
            use_container_width=True
        ):

            with st.spinner(t["analysing"]):

                try:

                    _, leaf_model, fruit_model, root_model = load_models()

                    name = None
                    confidence = None

                    # LEAF MODEL

                    if selected_part == "Leaf":

                        name, confidence = classify_image(
                            image,
                            leaf_model,
                            LEAF_CLASSES,
                            True
                        )

                    # FRUIT MODEL

                    elif selected_part == "Fruit":

                        name, confidence = classify_image(
                            image,
                            fruit_model,
                            FRUIT_CLASSES,
                            False
                        )

                    # ROOT MODEL

                    elif selected_part == "Root":

                        result = root_model.predict(
                            source=image,
                            imgsz=512,
                            conf=ROOT_CONFIDENCE_THRESHOLD,
                            verbose=False
                        )[0]

                        if (
                            result.boxes is not None
                            and len(result.boxes) > 0
                        ):

                            best_index = int(
                                result.boxes.conf.cpu().numpy().argmax()
                            )

                            class_id = int(
                                result.boxes.cls[best_index].item()
                            )

                            confidence = float(
                                result.boxes.conf[best_index].item()
                            )

                            name = ROOT_CLASSES.get(
                                class_id,
                                "unknown"
                            )

                    st.session_state["prediction"] = name
                    st.session_state["confidence"] = confidence
                    st.session_state["prediction_part"] = selected_part

                    st.session_state["stage"] = "result"

                    st.rerun()

                except Exception as e:
                    st.error(f"{t['error']}: {e}")

    if st.button(t["back"]):
        st.session_state["stage"] = "upload"
        st.session_state.pop("input_mode", None)
        st.rerun()


# =========================================================
# PAGE 4: FINAL RESULT
# =========================================================

elif st.session_state["stage"] == "result":

    name = st.session_state.get("prediction")

    confidence = st.session_state.get("confidence")

    if name is None:

        st.warning(t["no_root"])

    else:

        st.subheader(t["result"])

        st.markdown(f"**{t['disease']}**")

        st.markdown(
            f"## {display_name(name, language)}"
        )

        if confidence is not None:

            st.metric(
                t["confidence"],
                f"{confidence:.2%}"
            )

        st.markdown(f"**{t['reason']}**")

        st.write(
            get_reason(name, language)
        )

    st.divider()

    if st.button(
        t["new_image"],
        type="primary",
        use_container_width=True
    ):
        reset_application()
        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(t["footer"])
