```python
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
    page_title="Tomato Disease Detection System",
    page_icon="🍅",
    layout="centered"
)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")

# Strict temporary validation threshold.
# IMPORTANT: This threshold is not a replacement for retraining.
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
        "select_image": "Select or capture a tomato plant image.",
        "next": "Detect Disease",
        "validate": "Validate Image",
        "valid": "Tomato plant image accepted.",
        "invalid": "Image rejected. Please upload a clear tomato plant image.",
        "part": "Select the tomato plant part",
        "leaf": "Leaf",
        "fruit": "Fruit",
        "root": "Root",
        "stem": "Stem",
        "unavailable": "Stem detection is unavailable because no Stem model has been trained.",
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
        "back": "Back",
        "new_image": "Choose Another Image",
        "validation_failed": "Disease detection is disabled because image validation failed.",
        "not_available": "Disease information is not available.",
        "strict_note": "Strict validation is enabled. Some genuine tomato images may also be rejected."
    },

    "اردو": {
        "subtitle": "مصنوعی ذہانت کے ذریعے ٹماٹر کی بیماریوں کی شناخت",
        "upload": "تصویر اپ لوڈ کریں",
        "camera": "کیمرہ",
        "select_image": "ٹماٹر کے پودے کی تصویر منتخب کریں یا کیمرے سے لیں۔",
        "next": "بیماری کی شناخت کریں",
        "validate": "تصویر کی تصدیق کریں",
        "valid": "ٹماٹر کے پودے کی تصویر قبول ہوگئی۔",
        "invalid": "تصویر مسترد ہوگئی۔ براہِ کرم ٹماٹر کے پودے کی واضح تصویر اپ لوڈ کریں۔",
        "part": "ٹماٹر کے پودے کا حصہ منتخب کریں",
        "leaf": "پتا",
        "fruit": "پھل",
        "root": "جڑ",
        "stem": "تنا",
        "unavailable": "تنے کی شناخت دستیاب نہیں کیونکہ اس کے لیے ماڈل تربیت یافتہ نہیں۔",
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
        "back": "واپس",
        "new_image": "نئی تصویر منتخب کریں",
        "validation_failed": "تصویر کی تصدیق ناکام ہونے کی وجہ سے بیماری کی شناخت بند ہے۔",
        "not_available": "اس بیماری کی وجہ سے متعلق معلومات دستیاب نہیں۔",
        "strict_note": "سخت تصدیق فعال ہے۔ کچھ اصل ٹماٹر تصاویر بھی مسترد ہو سکتی ہیں۔"
    }
}

# =========================================================
# DISEASE DISPLAY NAMES
# =========================================================

DISPLAY_NAMES = {
    "Blossom_end_rot": (
        "Blossom-end Rot", "پھول والے سرے کا سڑاؤ"
    ),
    "Early_Blight": (
        "Early Blight", "ابتدائی جھلساؤ"
    ),
    "Late_Blight": (
        "Late Blight", "پچھیتی جھلساؤ"
    ),
    "fusarium_crown_rot": (
        "Fusarium Crown Rot", "فیوزیریم سے نچلے تنے کا سڑاؤ"
    ),
    "fusarium_wilt": (
        "Fusarium Wilt", "فیوزیریم سے مرجھاؤ"
    ),
    "healthy_root": (
        "Healthy Root", "صحت مند جڑ"
    ),
    "phytophthora_rot": (
        "Phytophthora Root Rot", "فائٹوفتھورا سے جڑوں کا سڑاؤ"
    ),
    "pythium_root_rot": (
        "Pythium Root Rot", "پائتھیم سے جڑوں کا سڑاؤ"
    ),
    "rhizoctonia_rot": (
        "Rhizoctonia Rot", "رائزوکٹونیا سے جڑوں کا سڑاؤ"
    ),
    "root_knot_nematode": (
        "Root-knot Nematode", "جڑوں میں گانٹھ پیدا کرنے والا نیماٹوڈ"
    ),
    "verticillium_wilt": (
        "Verticillium Wilt", "ورٹیسیلیم سے مرجھاؤ"
    ),
    "Tomato Yellow Leaf Curl Virus": (
        "Tomato Yellow Leaf Curl Virus", "ٹماٹر کے پتوں کے مڑنے کا وائرس"
    ),
    "Tomato Mosaic Virus": (
        "Tomato Mosaic Virus", "ٹماٹر موزیک وائرس"
    ),
    "Septoria Leaf Spot": (
        "Septoria Leaf Spot", "سیپٹوریا پتوں کے دھبے"
    ),
    "Leaf Miner Damage": (
        "Leaf Miner Damage", "پتوں میں سرنگ بنانے والے کیڑے کا نقصان"
    ),
    "Whitefly Damage": (
        "Whitefly Damage", "سفید مکھی کا نقصان"
    ),
    "Spider Mites": (
        "Spider Mite Damage", "مائٹس کا نقصان"
    )
}

# =========================================================
# DISEASE REASONS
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
        "The model did not identify symptoms of the trained diseases.",
        "ماڈل نے تربیت یافتہ بیماریوں کی علامات شناخت نہیں کیں۔"
    ),
    "Late Blight": (
        "Water-soaked leaf lesions that can spread rapidly in humid conditions.",
        "پتوں پر پانی جیسے گیلے دھبے جو مرطوب موسم میں پھیل سکتے ہیں۔"
    ),
    "Leaf Miner Damage": (
        "Winding tunnels made by insect larvae inside leaf tissue.",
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
        "The root model could not match the condition to a named disease.",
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


def reset_application():
    for key in [
        "stage",
        "image_bytes",
        "image_hash",
        "validation_done",
        "validation_score",
        "selected_part",
        "prediction",
        "confidence",
        "prediction_part",
        "root_image"
    ]:
        st.session_state.pop(key, None)

    st.session_state["stage"] = "upload"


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

    prediction = validator.predict(arr, verbose=0)

    score = float(
        np.asarray(prediction).reshape(-1)[0]
    )

    if not np.isfinite(score) or score < 0 or score > 1:
        raise ValueError("Invalid validator prediction score.")

    return score, score >= VALIDATION_THRESHOLD


# =========================================================
# LEAF AND FRUIT CLASSIFICATION
# =========================================================

def classify_image(image, model, classes, use_preprocessing):
    arr = prepare_image(image)

    if use_preprocessing:
        arr = preprocess_input(arr.copy())

    arr = np.expand_dims(arr, axis=0)

    prediction = model.predict(arr, verbose=0)[0]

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
# PAGE 1: IMAGE UPLOAD OR CAMERA
# =========================================================

if st.session_state["stage"] == "upload":

    st.subheader(t["select_image"])

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"**{t['upload']}**")

        uploaded = st.file_uploader(
            t["upload"],
            type=["jpg", "jpeg", "png"],
            key="new_upload"
        )

    with col2:
        st.markdown(f"**{t['camera']}**")

        camera = st.camera_input(
            t["camera"],
            key="new_camera"
        )

    selected_file = camera if camera is not None else uploaded

    if selected_file is not None:

        try:
            image_bytes = selected_file.getvalue()
            image = Image.open(
                selected_file
            ).convert("RGB")

            st.session_state["image_bytes"] = image_bytes

            st.session_state["image_hash"] = hashlib.sha256(
                image_bytes
            ).hexdigest()

            st.image(
                image,
                caption=t["select_image"],
                use_container_width=True
            )

            if st.button(
                t["next"],
                type="primary",
                use_container_width=True
            ):
                st.session_state["stage"] = "validation"
                st.rerun()

        except Exception as e:
            st.error(f"{t['error']}: {e}")


# =========================================================
# PAGE 2: IMAGE VALIDATION
# =========================================================

elif st.session_state["stage"] == "validation":

    st.subheader(t["validate"])

    if "image_bytes" not in st.session_state:
        reset_application()
        st.rerun()

    image = Image.open(
        __import__("io").BytesIO(
            st.session_state["image_bytes"]
        )
    ).convert("RGB")

    st.image(
        image,
        caption=t["select_image"],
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
        st.rerun()


# =========================================================
# PAGE 2B: REJECTED IMAGE
# =========================================================

elif st.session_state["stage"] == "rejected":

    st.subheader(t["invalid"])

    image = Image.open(
        __import__("io").BytesIO(
            st.session_state["image_bytes"]
        )
    ).convert("RGB")

    st.image(image, use_container_width=True)

    st.error(t["invalid"])

    st.metric(
        t["validator_score"],
        f"{st.session_state['validation_score']:.2%}"
    )

    st.caption(t["strict_note"])

    st.warning(t["validation_failed"])

    if st.button(
        t["new_image"],
        type="primary",
        use_container_width=True
    ):
        reset_application()
        st.rerun()


# =========================================================
# PAGE 3: SELECT PLANT PART
# =========================================================

elif st.session_state["stage"] == "part":

    st.subheader(t["part"])

    image = Image.open(
        __import__("io").BytesIO(
            st.session_state["image_bytes"]
        )
    ).convert("RGB")

    st.image(
        image,
        caption=t["valid"],
        use_container_width=True
    )

    st.success(t["valid"])

    st.metric(
        t["validator_score"],
        f"{st.session_state['validation_score']:.2%}"
    )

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
        format_func=lambda x: part_labels[x]
    )

    st.session_state["selected_part"] = selected_part

    if selected_part == "Stem":
        st.warning(t["unavailable"])

    else:
        if st.button(
            t["next"],
            type="primary",
            use_container_width=True
        ):
            st.session_state["stage"] = "result"
            st.rerun()

    if st.button(t["back"]):
        st.session_state["stage"] = "upload"
        st.rerun()


# =========================================================
# PAGE 4: DISEASE DETECTION RESULT
# =========================================================

elif st.session_state["stage"] == "result":

    selected_part = st.session_state.get("selected_part")

    image = Image.open(
        __import__("io").BytesIO(
            st.session_state["image_bytes"]
        )
    ).convert("RGB")

    st.image(
        image,
        caption=t["result"],
        use_container_width=True
    )

    if selected_part == "Stem":
        st.warning(t["unavailable"])

    else:

        if "prediction" not in st.session_state:

            with st.spinner(t["analysing"]):

                try:

                    _, leaf_model, fruit_model, root_model = load_models()

                    name = None
                    confidence = None
                    root_image = None

                    # -------------------------------------
                    # LEAF
                    # -------------------------------------

                    if selected_part == "Leaf":

                        name, confidence = classify_image(
                            image,
                            leaf_model,
                            LEAF_CLASSES,
                            True
                        )

                    # -------------------------------------
                    # FRUIT
                    # -------------------------------------

                    elif selected_part == "Fruit":

                        name, confidence = classify_image(
                            image,
                            fruit_model,
                            FRUIT_CLASSES,
                            False
                        )

                    # -------------------------------------
                    # ROOT
                    # -------------------------------------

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

                    st.session_state["prediction"] = name
                    st.session_state["confidence"] = confidence
                    st.session_state["prediction_part"] = selected_part
                    st.session_state["root_image"] = root_image

                except Exception as e:
                    st.error(f"{t['error']}: {e}")
                    st.stop()

        # ---------------------------------------------
        # SHOW RESULT
        # ---------------------------------------------

        name = st.session_state.get("prediction")
        confidence = st.session_state.get("confidence")

        st.divider()
        st.subheader(t["result"])

        if st.session_state.get("root_image") is not None:

            st.image(
                st.session_state["root_image"],
                caption=t["result"],
                use_container_width=True
            )

        if name is None:

            st.warning(t["no_root"])

        else:

            st.markdown(f"### {t['disease']}")
            st.markdown(f"## {display_name(name, language)}")

            if confidence is not None:
                st.metric(
                    t["confidence"],
                    f"{confidence:.2%}"
                )

            if name in ("Healthy", "healthy_root"):
                st.success(t["healthy"])

            elif name == "unknown":
                st.warning(t["unknown"])

            st.markdown(f"**{t['reason']}**")
            st.write(get_reason(name, language))

            if language == "English":
                st.caption(
                    "Note: This is an AI model prediction, not a laboratory "
                    "diagnosis. Results may be incorrect and should be "
                    "independently verified."
                )
            else:
                st.caption(
                    "نوٹ: یہ مصنوعی ذہانت کے ماڈل کی پیش گوئی ہے، "
                    "لیبارٹری تشخیص نہیں۔ نتیجہ غلط بھی ہو سکتا ہے، "
                    "اس لیے اس کی آزادانہ تصدیق ضروری ہے۔"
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
```
