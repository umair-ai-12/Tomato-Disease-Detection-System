
import os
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
    page_title="Tomato Disease Detection",
    page_icon="🍅",
    layout="centered"
)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")

VALIDATION_THRESHOLD = 0.50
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
        "upload": "Upload a tomato plant image",
        "camera": "Or take a photo using your camera",
        "validate": "Validate Image",
        "valid": "Tomato plant image accepted.",
        "invalid": "Invalid image. Please upload a tomato plant image.",
        "part": "Which part of the tomato plant is shown?",
        "leaf": "Leaf",
        "fruit": "Fruit",
        "root": "Root",
        "stem": "Stem",
        "unavailable": "Stem detection is unavailable because no Stem model has been trained.",
        "detect": "Detect Disease",
        "result": "Detection Result",
        "disease": "Disease Name",
        "confidence": "Confidence Score",
        "reason": "Reason",
        "validating": "Validating image...",
        "analysing": "Analysing image...",
        "no_root": "No root disease was detected. Try a clearer image.",
        "unknown": "The root model classified this result as unknown.",
        "healthy": "The model predicts a healthy plant part.",
        "validator_score": "Tomato validation score",
        "footer": "Academic AI Project | Tomato Disease Detection",
        "error": "An error occurred",
        "validation_failed": "Disease detection is disabled because image validation failed.",
        "not_available": "Disease information is not available."
    },

    "اردو": {
        "subtitle": "مصنوعی ذہانت کے ذریعے ٹماٹر کی بیماریوں کی شناخت",
        "upload": "ٹماٹر کے پودے کی تصویر اپ لوڈ کریں",
        "camera": "یا کیمرے سے تصویر لیں",
        "validate": "تصویر کی تصدیق کریں",
        "valid": "ٹماٹر کے پودے کی تصویر قبول ہوگئی۔",
        "invalid": "غلط تصویر۔ براہِ کرم ٹماٹر کے پودے کی تصویر اپ لوڈ کریں۔",
        "part": "تصویر میں ٹماٹر کے پودے کا کون سا حصہ ہے؟",
        "leaf": "پتا",
        "fruit": "پھل",
        "root": "جڑ",
        "stem": "تنا",
        "unavailable": "تنے کی شناخت دستیاب نہیں کیونکہ اس کے لیے ماڈل تربیت نہیں دیا گیا۔",
        "detect": "بیماری کی شناخت کریں",
        "result": "شناخت کا نتیجہ",
        "disease": "بیماری کا نام",
        "confidence": "اعتماد کا اسکور",
        "reason": "وجہ",
        "validating": "تصویر کی تصدیق کی جا رہی ہے...",
        "analysing": "تصویر کا تجزیہ کیا جا رہا ہے...",
        "no_root": "جڑ کی کوئی بیماری شناخت نہیں ہوئی۔ زیادہ واضح تصویر آزمائیں۔",
        "unknown": "جڑ کے ماڈل نے اس نتیجے کو نامعلوم قرار دیا ہے۔",
        "healthy": "ماڈل کے مطابق پودے کا یہ حصہ صحت مند ہے۔",
        "validator_score": "ٹماٹر کی تصدیق کا اسکور",
        "footer": "تعلیمی مصنوعی ذہانت کا منصوبہ | ٹماٹر کی بیماریوں کی شناخت",
        "error": "خرابی پیش آگئی",
        "validation_failed": "تصویر کی تصدیق ناکام ہونے کی وجہ سے بیماری کی شناخت بند ہے۔",
        "not_available": "اس بیماری کی وجہ سے متعلق معلومات دستیاب نہیں۔"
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
        "Rhizoctonia Root Rot",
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
# Only disease name, confidence and reason are displayed.
# =========================================================

REASONS = {

    "Bacterial Spot": (
        "Dark bacterial spots and sometimes yellow areas on leaves.",
        "پتوں پر بیکٹیریا سے بننے والے سیاہ دھبے اور بعض اوقات پیلے حصے۔"
    ),

    "Early Blight": (
        "Brown leaf lesions, often showing circular concentric rings.",
        "پتوں پر بھورے دھبے جن میں اکثر گول حلقے نظر آتے ہیں۔"
    ),

    "Healthy": (
        "The model did not identify symptoms of the trained leaf diseases.",
        "ماڈل نے تربیت یافتہ پتوں کی بیماریوں کی علامات شناخت نہیں کیں۔"
    ),

    "Late Blight": (
        "Water-soaked leaf lesions that can spread rapidly in humid conditions.",
        "پتوں پر پانی جیسے گیلے دھبے جو مرطوب موسم میں پھیل سکتے ہیں۔"
    ),

    "Leaf Miner Damage": (
        "Winding tunnels or mines made by insect larvae inside leaf tissue.",
        "کیڑے کی سنڈی کے باعث پتوں کے اندر بننے والی ٹیڑھی میڑھی سرنگیں۔"
    ),

    "Leaf Mold": (
        "Yellow patches on upper leaf surfaces and mold growth underneath.",
        "پتے کے اوپر پیلے دھبے اور نچلی سطح پر پھپھوندی۔"
    ),

    "Powdery Mildew": (
        "White powder-like patches on leaf surfaces.",
        "پتوں کی سطح پر سفید پاؤڈر جیسے دھبے۔"
    ),

    "Septoria Leaf Spot": (
        "Small circular spots with pale centres and dark margins.",
        "چھوٹے گول دھبے جن کے درمیان ہلکا اور کنارے گہرے ہوتے ہیں۔"
    ),

    "Spider Mites": (
        "Fine stippling, bronzing and sometimes webbing on leaves.",
        "پتوں پر باریک نقطے، کانسی جیسا رنگ اور بعض اوقات جالا۔"
    ),

    "Target Spot": (
        "Brown circular lesions, sometimes with concentric patterns.",
        "پتوں پر بھورے گول دھبے جن میں بعض اوقات حلقے بن جاتے ہیں۔"
    ),

    "Tomato Mosaic Virus": (
        "Mosaic patterns, mottling and distorted leaf appearance.",
        "پتوں پر مختلف رنگوں کے نقش، دھبے اور ٹیڑھی شکل۔"
    ),

    "Tomato Yellow Leaf Curl Virus": (
        "Leaf curling, yellowing and stunted plant growth.",
        "پتوں کا مڑنا، پیلا ہونا اور پودے کی بڑھوتری رک جانا۔"
    ),

    "Whitefly Damage": (
        "White insects under leaves, yellowing and sticky honeydew.",
        "پتوں کے نیچے سفید چھوٹے کیڑے، پیلاہٹ اور چپچپا مادہ۔"
    ),

    "Anthracnose": (
        "Sunken dark lesions, especially on ripening tomato fruit.",
        "خصوصاً پکنے والے ٹماٹر پر دھنسے ہوئے سیاہ دھبے۔"
    ),

    "Blossom_end_rot": (
        "Dark, sunken patches at the blossom end of the fruit.",
        "پھل کے نچلے سرے پر سیاہ اور دھنسے ہوئے دھبے۔"
    ),

    "Cracking": (
        "Visible splits or cracks across the tomato fruit surface.",
        "ٹماٹر کے پھل کی سطح پر نظر آنے والی دراڑیں یا شگاف۔"
    ),

    "Early_Blight": (
        "Dark lesions and decay-like damage on fruit.",
        "پھل پر گہرے دھبے اور گلنے سڑنے جیسا نقصان۔"
    ),

    "Fruitworm": (
        "Entry holes, feeding damage and damaged fruit tissue.",
        "پھل میں سوراخ، کیڑے کے کھانے کے نشانات اور اندرونی نقصان۔"
    ),

    "Healthy": (
        "The model did not identify symptoms of the trained fruit diseases.",
        "ماڈل نے تربیت یافتہ پھلوں کی بیماریوں کی علامات شناخت نہیں کیں۔"
    ),

    "Late_Blight": (
        "Water-soaked lesions and fruit decay.",
        "پھل پر پانی جیسے دھبے اور گلنے کی علامات۔"
    ),

    "Mold": (
        "Visible mold-like growth or fruit decay.",
        "پھل پر پھپھوندی جیسی تہہ یا گلنے سڑنے کی علامات۔"
    ),

    "fusarium_crown_rot": (
        "Crown lesions, wilting or decline near the lower stem.",
        "نچلے تنے کے قریب دھبے، مرجھانا یا پودے کی کمزوری۔"
    ),

    "fusarium_wilt": (
        "Yellowing and wilting associated with impaired water movement.",
        "پتوں کا پیلا ہونا اور پانی کی ترسیل متاثر ہونے سے مرجھانا۔"
    ),

    "healthy_root": (
        "The model detected the healthy-root category.",
        "ماڈل نے جڑ کو صحت مند قرار دیا ہے۔"
    ),

    "phytophthora_rot": (
        "Root decay, discolouration and wilting associated with wet soil.",
        "گیلی مٹی سے وابستہ جڑوں کا گلنا، رنگ بدلنا اور مرجھانا۔"
    ),

    "pythium_root_rot": (
        "Soft, discoloured or decaying root tissue.",
        "جڑوں کا نرم ہونا، رنگ بدلنا یا گلنا۔"
    ),

    "rhizoctonia_rot": (
        "Brown lesions and damaged root tissue.",
        "جڑوں پر بھورے دھبے اور ٹشو کو نقصان۔"
    ),

    "root_knot_nematode": (
        "Swollen root areas or galls caused by root-knot nematodes.",
        "روٹ ناٹ نیماٹوڈ کے باعث جڑوں پر گانٹھیں یا سوجن۔"
    ),

    "unknown": (
        "The root model could not match the detected condition to a named disease.",
        "جڑ کا ماڈل اس کیفیت کو کسی مخصوص بیماری سے نہیں ملا سکا۔"
    ),

    "verticillium_wilt": (
        "Yellowing and wilting associated with vascular damage.",
        "پودے کی پانی کی نالیوں کو نقصان پہنچنے سے پیلاہٹ اور مرجھانا۔"
    )
}

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def display_name(name, language):

    en, ur = DISPLAY_NAMES.get(
        name,
        (name.replace("_", " "), name.replace("_", " "))
    )

    return en if language == "English" else ur


def get_reason(name, language):

    if name not in REASONS:
        return TEXT[language]["not_available"]

    reason = REASONS[name]

    return reason[0] if language == "English" else reason[1]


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

    return (
        classes[index],
        float(prediction[index])
    )


# =========================================================
# CLEAR PREVIOUS RESULTS
# =========================================================

def clear_results():

    keys = [
        "validation_done",
        "validation_score",
        "validated_image_hash",
        "prediction",
        "confidence",
        "prediction_part",
        "prediction_image_hash",
        "root_image"
    ]

    for key in keys:
        st.session_state.pop(key, None)


# =========================================================
# MAIN APPLICATION
# =========================================================

st.title("🍅 Tomato Disease Detection")

language = st.selectbox(
    "Language / زبان",
    ["English", "اردو"]
)

t = TEXT[language]

st.write(t["subtitle"])

st.divider()

# =========================================================
# IMAGE INPUT
# =========================================================

st.subheader(t["upload"])

uploaded = st.file_uploader(
    t["upload"],
    type=["jpg", "jpeg", "png"],
    key="uploaded_image"
)

camera = st.camera_input(
    t["camera"],
    key="camera_image"
)

image_file = camera if camera is not None else uploaded

# =========================================================
# IMAGE VALIDATION AND CLASSIFICATION
# =========================================================

if image_file is not None:

    image_bytes = image_file.getvalue()

    image_hash = hashlib.sha256(
        image_bytes
    ).hexdigest()

    # Reset results whenever the input image changes
    if st.session_state.get("current_image_hash") != image_hash:

        clear_results()

        st.session_state["current_image_hash"] = image_hash

    try:

        image = Image.open(image_file).convert("RGB")

    except Exception:

        st.error(t["invalid"])
        st.stop()

    st.image(
        image,
        caption=t["upload"],
        use_container_width=True
    )

    # =====================================================
    # VALIDATE BUTTON
    # =====================================================

    if st.button(
        t["validate"],
        type="primary"
    ):

        clear_results()

        with st.spinner(t["validating"]):

            try:

                validator, _, _, _ = load_models()

                score, valid = validate_tomato(
                    image,
                    validator
                )

                st.session_state["validation_done"] = bool(valid)

                st.session_state["validation_score"] = score

                st.session_state["validated_image_hash"] = image_hash

            except Exception as e:

                st.error(f"{t['error']}: {e}")
                st.stop()

    # =====================================================
    # CHECK CURRENT IMAGE VALIDATION
    # =====================================================

    is_validated = (
        st.session_state.get("validation_done") is True
        and st.session_state.get("validated_image_hash") == image_hash
    )

    is_rejected = (
        st.session_state.get("validation_done") is False
        and st.session_state.get("validated_image_hash") == image_hash
    )

    # =====================================================
    # ACCEPTED IMAGE
    # =====================================================

    if is_validated:

        score = st.session_state["validation_score"]

        st.success(t["valid"])

        st.metric(
            t["validator_score"],
            f"{score:.2%}"
        )

        st.subheader(t["part"])

        labels = {
            t["leaf"]: "Leaf",
            t["fruit"]: "Fruit",
            t["root"]: "Root",
            t["stem"]: "Stem"
        }

        selected_label = st.radio(
            t["part"],
            list(labels.keys()),
            horizontal=True
        )

        selected_part = labels[selected_label]

        # =================================================
        # STEM NOT AVAILABLE
        # =================================================

        if selected_part == "Stem":

            st.warning(t["unavailable"])

            st.session_state.pop("prediction", None)
            st.session_state.pop("confidence", None)
            st.session_state.pop("prediction_part", None)
            st.session_state.pop("prediction_image_hash", None)
            st.session_state.pop("root_image", None)

        # =================================================
        # DISEASE DETECTION
        # =================================================

        else:

            if st.button(
                t["detect"],
                type="primary"
            ):

                # Remove old prediction before new inference
                st.session_state.pop("prediction", None)
                st.session_state.pop("confidence", None)
                st.session_state.pop("prediction_part", None)
                st.session_state.pop("prediction_image_hash", None)
                st.session_state.pop("root_image", None)

                with st.spinner(t["analysing"]):

                    try:

                        _, leaf_model, fruit_model, root_model = load_models()

                        name = None
                        confidence = None
                        root_image = None

                        # ---------------------------------
                        # LEAF DETECTION
                        # ---------------------------------

                        if selected_part == "Leaf":

                            name, confidence = classify_image(
                                image,
                                leaf_model,
                                LEAF_CLASSES,
                                True
                            )

                        # ---------------------------------
                        # FRUIT DETECTION
                        # ---------------------------------

                        elif selected_part == "Fruit":

                            name, confidence = classify_image(
                                image,
                                fruit_model,
                                FRUIT_CLASSES,
                                False
                            )

                        # ---------------------------------
                        # ROOT DETECTION
                        # ---------------------------------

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

                                root_image = result.plot()

                        # Save current prediction
                        st.session_state["prediction"] = name

                        st.session_state["confidence"] = confidence

                        st.session_state["prediction_part"] = selected_part

                        st.session_state["prediction_image_hash"] = image_hash

                        st.session_state["root_image"] = root_image

                    except Exception as e:

                        st.error(f"{t['error']}: {e}")

    # =====================================================
    # REJECTED IMAGE
    # =====================================================

    elif is_rejected:

        st.error(t["invalid"])

        st.metric(
            t["validator_score"],
            f"{st.session_state['validation_score']:.2%}"
        )

        st.warning(t["validation_failed"])

# =========================================================
# DISPLAY FINAL RESULT
# =========================================================

if (
    st.session_state.get("prediction_part") in ["Leaf", "Fruit", "Root"]
    and st.session_state.get("prediction_image_hash")
    == st.session_state.get("current_image_hash")
    and st.session_state.get("validated_image_hash")
    == st.session_state.get("current_image_hash")
    and st.session_state.get("validation_done") is True
):

    name = st.session_state.get("prediction")

    confidence = st.session_state.get("confidence")

    st.divider()

    st.subheader(t["result"])

    # Root detection visualization
    if st.session_state.get("root_image") is not None:

        st.image(
            st.session_state["root_image"],
            caption=t["result"],
            use_container_width=True
        )

    # No root detection
    if name is None:

        st.warning(t["no_root"])

    else:

        # Disease name
        st.markdown(f"### {t['disease']}")

        st.markdown(
            f"## {display_name(name, language)}"
        )

        # Confidence score
        if confidence is not None:

            st.metric(
                t["confidence"],
                f"{confidence:.2%}"
            )

        # Healthy or unknown message
        if name in ("Healthy", "healthy_root"):

            st.success(t["healthy"])

        elif name == "unknown":

            st.warning(t["unknown"])

        # Disease reason
        st.markdown(f"**{t['reason']}**")

        st.write(
            get_reason(name, language)
        )

        # AI prediction disclaimer
        if language == "English":

            st.caption(
                "Note: This is an AI model prediction, not a laboratory diagnosis. "
                "Results may be incorrect and should be independently verified."
            )

        else:

            st.caption(
                "نوٹ: یہ مصنوعی ذہانت کے ماڈل کی پیش گوئی ہے، "
                "لیبارٹری تشخیص نہیں۔ نتیجہ غلط بھی ہو سکتا ہے، "
                "اس لیے اس کی آزادانہ تصدیق ضروری ہے۔"
            )

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(t["footer"])
