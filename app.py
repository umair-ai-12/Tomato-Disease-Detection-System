```python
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

VALIDATION_THRESHOLD = 0.95
ROOT_CONFIDENCE_THRESHOLD = 0.25

APP_BUILD_ID = "TOMATO-APP-2026-12-27"


# =========================================================
# CLASS NAMES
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
        "title": "Tomato Disease Detection System",
        "subtitle": "Upload or capture a tomato plant image to detect diseases.",
        "upload": "Upload Image",
        "camera": "Camera",
        "preview": "Uploaded Image",
        "validate": "Validate Image",
        "validating": "Validating image...",
        "valid": "Tomato plant image accepted.",
        "invalid": "This is a non-tomato image. Please upload a correct tomato plant image.",
        "score": "Tomato Validation Score",
        "part_question": "Which part of the tomato plant is shown in this image?",
        "leaf": "Leaf",
        "fruit": "Fruit",
        "stem": "Stem",
        "root": "Root",
        "stem_unavailable": "Stem disease detection is currently unavailable.",
        "continue": "Continue",
        "detect": "Detect Disease",
        "detecting": "Detecting disease...",
        "disease": "Disease Name",
        "confidence": "Confidence Score",
        "reason": "Why does this disease occur?",
        "new_image": "Upload New Image",
        "select_image": "Please upload or capture an image first.",
        "select_part": "Please select a plant part.",
        "error": "Something went wrong while processing the image.",
        "model_error": "Unable to load the required models.",
        "language": "Language",
        "healthy": "Healthy",
        "unknown": "Unknown"
    },

    "Urdu": {
        "title": "ٹماٹر کی بیماریوں کی شناخت کا نظام",
        "subtitle": "بیماری کی شناخت کے لیے ٹماٹر کے پودے کی تصویر اپلوڈ کریں یا کیمرے سے لیں۔",
        "upload": "تصویر اپلوڈ کریں",
        "camera": "کیمرہ",
        "preview": "اپلوڈ کی گئی تصویر",
        "validate": "تصویر کی تصدیق کریں",
        "validating": "تصویر کی تصدیق کی جا رہی ہے...",
        "valid": "ٹماٹر کے پودے کی تصویر درست ہے۔",
        "invalid": "یہ ٹماٹر کے پودے کی تصویر نہیں ہے۔ براہِ کرم درست تصویر اپلوڈ کریں۔",
        "score": "ٹماٹر کی تصدیق کا اسکور",
        "part_question": "اس تصویر میں ٹماٹر کے پودے کا کون سا حصہ موجود ہے؟",
        "leaf": "پتا",
        "fruit": "پھل",
        "stem": "تنا",
        "root": "جڑ",
        "stem_unavailable": "تنے کی بیماریوں کی شناخت فی الحال دستیاب نہیں ہے۔",
        "continue": "آگے بڑھیں",
        "detect": "بیماری کی شناخت کریں",
        "detecting": "بیماری کی شناخت کی جا رہی ہے...",
        "disease": "بیماری کا نام",
        "confidence": "اعتماد کا اسکور",
        "reason": "یہ بیماری کیوں ہوتی ہے؟",
        "new_image": "نئی تصویر اپلوڈ کریں",
        "select_image": "براہِ کرم پہلے تصویر اپلوڈ کریں یا کیمرے سے لیں۔",
        "select_part": "براہِ کرم پودے کا حصہ منتخب کریں۔",
        "error": "تصویر پر کارروائی کرتے ہوئے مسئلہ پیش آیا۔",
        "model_error": "ضروری ماڈلز لوڈ نہیں ہو سکے۔",
        "language": "زبان",
        "healthy": "صحت مند",
        "unknown": "نامعلوم"
    }
}


# =========================================================
# DISEASE DISPLAY NAMES
# =========================================================

DISPLAY_NAMES = {
    "Bacterial Spot": "Bacterial Spot",
    "Early Blight": "Early Blight",
    "Healthy": "Healthy",
    "Late Blight": "Late Blight",
    "Leaf Miner Damage": "Leaf Miner Damage",
    "Leaf Mold": "Leaf Mold",
    "Powdery Mildew": "Powdery Mildew",
    "Septoria Leaf Spot": "Septoria Leaf Spot",
    "Spider Mites": "Spider Mites",
    "Target Spot": "Target Spot",
    "Tomato Mosaic Virus": "Tomato Mosaic Virus",
    "Tomato Yellow Leaf Curl Virus": "Tomato Yellow Leaf Curl Virus",
    "Whitefly Damage": "Whitefly Damage",

    "Anthracnose": "Anthracnose",
    "Blossom_end_rot": "Blossom End Rot",
    "Cracking": "Fruit Cracking",
    "Early_Blight": "Early Blight",
    "Fruitworm": "Fruitworm Damage",
    "Late_Blight": "Late Blight",
    "Mold": "Fruit Mold",

    "fusarium_crown_rot": "Fusarium Crown Rot",
    "fusarium_wilt": "Fusarium Wilt",
    "healthy_root": "Healthy Root",
    "phytophthora_rot": "Phytophthora Root Rot",
    "pythium_root_rot": "Pythium Root Rot",
    "rhizoctonia_rot": "Rhizoctonia Root Rot",
    "root_knot_nematode": "Root-Knot Nematode",
    "unknown": "Unknown Root Condition",
    "verticillium_wilt": "Verticillium Wilt"
}


# =========================================================
# DISEASE REASONS
# =========================================================

REASONS = {
    "Bacterial Spot": {
        "English": "Caused by bacterial pathogens. It spreads through infected seeds, splashing water, contaminated tools and humid conditions.",
        "Urdu": "یہ بیماری بیکٹیریا کی وجہ سے ہوتی ہے۔ متاثرہ بیج، پانی کے چھینٹے، آلودہ اوزار اور زیادہ نمی اس کے پھیلاؤ کا سبب بن سکتے ہیں۔"
    },
    "Early Blight": {
        "English": "Caused by the fungus Alternaria solani. Warm weather, leaf wetness and infected plant debris encourage its development.",
        "Urdu": "یہ بیماری Alternaria solani فنگس کی وجہ سے ہوتی ہے۔ گرم موسم، پتوں پر نمی اور متاثرہ پودوں کی باقیات اس کے پھیلاؤ میں مدد دیتی ہیں۔"
    },
    "Healthy": {
        "English": "No disease symptoms were identified by the model in this image.",
        "Urdu": "ماڈل نے اس تصویر میں بیماری کی واضح علامات شناخت نہیں کیں۔"
    },
    "Late Blight": {
        "English": "Caused by Phytophthora infestans. Cool, wet weather and prolonged moisture favor the disease.",
        "Urdu": "یہ بیماری Phytophthora infestans کی وجہ سے ہوتی ہے۔ ٹھنڈا اور نم موسم اس بیماری کے پھیلاؤ میں مدد دیتا ہے۔"
    },
    "Leaf Miner Damage": {
        "English": "Caused by leaf-mining insect larvae that feed inside leaves and create tunnels.",
        "Urdu": "یہ نقصان پتوں کے اندر سرنگیں بنانے والے کیڑوں کے لاروا کی وجہ سے ہوتا ہے۔"
    },
    "Leaf Mold": {
        "English": "Caused by Passalora fulva. High humidity and poor air circulation encourage infection.",
        "Urdu": "یہ بیماری Passalora fulva فنگس کی وجہ سے ہوتی ہے۔ زیادہ نمی اور ہوا کی کم آمدورفت اس کے پھیلاؤ کا سبب بنتی ہے۔"
    },
    "Powdery Mildew": {
        "English": "Caused by powdery mildew fungi. Humidity, poor air circulation and favorable temperatures encourage its development.",
        "Urdu": "یہ بیماری پاؤڈری میلڈیو فنگس کی وجہ سے ہوتی ہے۔ نمی، ہوا کی کم آمدورفت اور موزوں درجہ حرارت اس کے پھیلاؤ میں مدد دیتے ہیں۔"
    },
    "Septoria Leaf Spot": {
        "English": "Caused by Septoria lycopersici. Infected plant debris, splashing water and wet leaves help spread the disease.",
        "Urdu": "یہ بیماری Septoria lycopersici فنگس کی وجہ سے ہوتی ہے۔ متاثرہ پودوں کی باقیات اور پانی کے چھینٹے اسے پھیلا سکتے ہیں۔"
    },
    "Spider Mites": {
        "English": "Caused by spider mites feeding on plant cells. Hot and dry conditions often favor their population growth.",
        "Urdu": "یہ نقصان اسپائیڈر مائٹس کے پتوں کے خلیات سے خوراک حاصل کرنے کی وجہ سے ہوتا ہے۔ گرم اور خشک موسم میں ان کی تعداد بڑھ سکتی ہے۔"
    },
    "Target Spot": {
        "English": "Caused by Corynespora cassiicola. Warm, humid conditions and wet foliage favor infection.",
        "Urdu": "یہ بیماری Corynespora cassiicola فنگس کی وجہ سے ہوتی ہے۔ گرم اور مرطوب موسم اس کے پھیلاؤ میں مدد دیتا ہے۔"
    },
    "Tomato Mosaic Virus": {
        "English": "Caused by Tomato mosaic virus. It can spread through contaminated tools, hands, seeds and infected plant material.",
        "Urdu": "یہ بیماری ٹماٹو موزیک وائرس کی وجہ سے ہوتی ہے۔ آلودہ اوزار، ہاتھ، بیج اور متاثرہ پودے اس کے پھیلاؤ کا سبب بن سکتے ہیں۔"
    },
    "Tomato Yellow Leaf Curl Virus": {
        "English": "Caused by Tomato yellow leaf curl virus, commonly transmitted by whiteflies.",
        "Urdu": "یہ بیماری ٹماٹو یلو لیف کرل وائرس کی وجہ سے ہوتی ہے جو عموماً سفید مکھی کے ذریعے پھیلتا ہے۔"
    },
    "Whitefly Damage": {
        "English": "Caused by whiteflies feeding on plant sap. Their feeding weakens plants and they can also transmit viruses.",
        "Urdu": "یہ نقصان سفید مکھی کے پودے کا رس چوسنے کی وجہ سے ہوتا ہے۔ سفید مکھی بعض وائرس بھی پھیلا سکتی ہے۔"
    },

    "Anthracnose": {
        "English": "Caused by Colletotrichum fungi. Warm, wet conditions and infected plant material encourage fruit infection.",
        "Urdu": "یہ بیماری Colletotrichum فنگس کی وجہ سے ہوتی ہے۔ گرم اور نم موسم اور متاثرہ پودوں کی باقیات پھل کو متاثر کر سکتی ہیں۔"
    },
    "Blossom_end_rot": {
        "English": "Usually associated with insufficient calcium reaching developing fruit, often due to irregular watering and water stress.",
        "Urdu": "یہ مسئلہ عموماً پھل تک کیلشیم کی مناسب مقدار نہ پہنچنے سے ہوتا ہے۔ بے قاعدہ آبپاشی اور پانی کی کمی اس کا سبب بن سکتی ہے۔"
    },
    "Cracking": {
        "English": "Often caused by sudden changes in water uptake, irregular irrigation and rapid fruit growth.",
        "Urdu": "یہ مسئلہ عموماً پانی کے اچانک زیادہ جذب ہونے، بے قاعدہ آبپاشی اور پھل کی تیز نشوونما کی وجہ سے ہوتا ہے۔"
    },
    "Early_Blight": {
        "English": "Caused by Alternaria solani. Warm weather and prolonged moisture encourage infection.",
        "Urdu": "یہ بیماری Alternaria solani فنگس کی وجہ سے ہوتی ہے۔ گرم موسم اور زیادہ نمی اس کے پھیلاؤ میں مدد دیتے ہیں۔"
    },
    "Fruitworm": {
        "English": "Caused by insect larvae feeding on tomato fruit and creating holes and internal damage.",
        "Urdu": "یہ نقصان کیڑوں کے لاروا کے پھل میں سوراخ کرنے اور اندرونی حصے کو کھانے کی وجہ سے ہوتا ہے۔"
    },
    "Late_Blight": {
        "English": "Caused by Phytophthora infestans. Cool and wet conditions favor infection.",
        "Urdu": "یہ بیماری Phytophthora infestans کی وجہ سے ہوتی ہے۔ ٹھنڈا اور نم موسم اس کے پھیلاؤ میں مدد دیتا ہے۔"
    },
    "Mold": {
        "English": "Usually associated with fungal growth encouraged by high humidity, damaged fruit and poor storage conditions.",
        "Urdu": "یہ مسئلہ عموماً فنگس کی نشوونما سے ہوتا ہے۔ زیادہ نمی، خراب پھل اور غیر مناسب ذخیرہ کرنے کے حالات اس کا سبب بن سکتے ہیں۔"
    },

    "fusarium_crown_rot": {
        "English": "Caused by Fusarium fungi infecting the crown and lower stem tissues, often favored by contaminated soil.",
        "Urdu": "یہ بیماری Fusarium فنگس کی وجہ سے ہوتی ہے جو پودے کے نچلے حصے اور کراؤن کو متاثر کرتی ہے۔"
    },
    "fusarium_wilt": {
        "English": "Caused by Fusarium oxysporum f. sp. lycopersici, a soil-borne fungus that affects water transport in the plant.",
        "Urdu": "یہ بیماری مٹی میں موجود Fusarium فنگس کی وجہ سے ہوتی ہے جو پودے میں پانی کی ترسیل کو متاثر کرتی ہے۔"
    },
    "healthy_root": {
        "English": "No clear root disease symptoms were identified by the model.",
        "Urdu": "ماڈل نے جڑوں میں بیماری کی واضح علامات شناخت نہیں کیں۔"
    },
    "phytophthora_rot": {
        "English": "Caused by Phytophthora pathogens. Waterlogged soil and excessive moisture favor root infection.",
        "Urdu": "یہ بیماری Phytophthora جراثیم کی وجہ سے ہوتی ہے۔ پانی کھڑا رہنے والی مٹی اور زیادہ نمی اس کے پھیلاؤ میں مدد دیتی ہے۔"
    },
    "pythium_root_rot": {
        "English": "Caused by Pythium pathogens, commonly associated with wet soil and poor drainage.",
        "Urdu": "یہ بیماری Pythium جراثیم کی وجہ سے ہوتی ہے اور عموماً زیادہ گیلی مٹی اور ناقص نکاسی سے منسلک ہوتی ہے۔"
    },
    "rhizoctonia_rot": {
        "English": "Caused by Rhizoctonia solani, a soil-borne fungus that can damage roots and the plant crown.",
        "Urdu": "یہ بیماری Rhizoctonia solani فنگس کی وجہ سے ہوتی ہے جو جڑوں اور پودے کے نچلے حصے کو نقصان پہنچا سکتی ہے۔"
    },
    "root_knot_nematode": {
        "English": "Caused by root-knot nematodes that enter roots and produce characteristic swellings or knots.",
        "Urdu": "یہ مسئلہ روٹ ناٹ نیماٹوڈز کی وجہ سے ہوتا ہے جو جڑوں میں داخل ہو کر گانٹھیں بناتے ہیں۔"
    },
    "unknown": {
        "English": "The model identified an unknown root condition that does not match its defined disease classes.",
        "Urdu": "ماڈل نے جڑوں کی ایسی کیفیت شناخت کی ہے جو اس کی موجودہ بیماریوں کی کلاسز سے واضح طور پر مطابقت نہیں رکھتی۔"
    },
    "verticillium_wilt": {
        "English": "Caused by Verticillium fungi in soil, which interfere with water movement through the plant.",
        "Urdu": "یہ بیماری مٹی میں موجود Verticillium فنگس کی وجہ سے ہوتی ہے جو پودے میں پانی کی ترسیل کو متاثر کرتی ہے۔"
    }
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def display_name(class_name):
    return DISPLAY_NAMES.get(class_name, class_name.replace("_", " "))


def get_reason(class_name, language):
    disease_info = REASONS.get(class_name, {})
    return disease_info.get(
        language,
        disease_info.get("English", "Disease information is unavailable.")
    )


def get_image(image_bytes):
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def reset_application():
    keys_to_clear = [
        "stage",
        "input_mode",
        "image_bytes",
        "image_hash",
        "validation_score",
        "validation_done",
        "validation_accepted",
        "selected_part",
        "disease_name",
        "confidence",
        "prediction_reason"
    ]

    for key in keys_to_clear:
        st.session_state.pop(key, None)

    st.session_state["stage"] = "upload"


def save_uploaded_image(uploaded_file):
    image_bytes = uploaded_file.getvalue()

    if not image_bytes:
        return False

    try:
        Image.open(io.BytesIO(image_bytes)).verify()
    except Exception:
        return False

    image_hash = hashlib.sha256(image_bytes).hexdigest()

    st.session_state["image_bytes"] = image_bytes
    st.session_state["image_hash"] = image_hash
    st.session_state["validation_done"] = False
    st.session_state["validation_accepted"] = False
    st.session_state["validation_score"] = 0.0
    st.session_state["selected_part"] = None
    st.session_state["stage"] = "preview"

    return True


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_models():

    validator_path = os.path.join(
        MODEL_DIR, "binary_validator_best.keras"
    )

    leaf_path = os.path.join(
        MODEL_DIR, "tomato_mobilenetv2_phase1_final.keras"
    )

    fruit_path = os.path.join(
        MODEL_DIR, "fruit_best_model.keras"
    )

    root_path = os.path.join(
        MODEL_DIR, "root_best.pt"
    )

    validator = tf.keras.models.load_model(
        validator_path,
        compile=False
    )

    leaf_model = tf.keras.models.load_model(
        leaf_path,
        compile=False
    )

    fruit_model = tf.keras.models.load_model(
        fruit_path,
        compile=False
    )

    root_model = YOLO(root_path)

    return validator, leaf_model, fruit_model, root_model


# =========================================================
# IMAGE PREPARATION
# =========================================================

def prepare_image(image):

    image = image.resize((224, 224))

    arr = np.asarray(image, dtype=np.float32)

    return arr


# =========================================================
# TOMATO IMAGE VALIDATION
# =========================================================

def validate_tomato(image, validator):

    arr = prepare_image(image)

    arr = preprocess_input(arr.copy())

    arr = np.expand_dims(arr, axis=0)

    prediction = validator.predict(arr, verbose=0)

    score = float(np.asarray(prediction).reshape(-1)[0])

    if not np.isfinite(score) or score < 0 or score > 1:
        raise ValueError("Invalid validator prediction score.")

    valid = score >= VALIDATION_THRESHOLD

    return score, valid


# =========================================================
# LEAF / FRUIT CLASSIFICATION
# =========================================================

def classify_image(image, model, classes, use_preprocess=False):

    arr = prepare_image(image)

    if use_preprocess:
        arr = preprocess_input(arr.copy())
    else:
        arr = arr / 255.0

    arr = np.expand_dims(arr, axis=0)

    prediction = model.predict(arr, verbose=0)

    prediction = np.asarray(prediction).reshape(-1)

    if len(prediction) != len(classes):
        raise ValueError(
            "Model output does not match the number of classes."
        )

    if not np.all(np.isfinite(prediction)):
        raise ValueError("Invalid classification prediction.")

    index = int(np.argmax(prediction))

    confidence = float(prediction[index]) * 100

    return classes[index], confidence


# =========================================================
# ROOT CLASSIFICATION
# =========================================================

def classify_root(image, root_model):

    results = root_model.predict(
        source=image,
        imgsz=640,
        conf=ROOT_CONFIDENCE_THRESHOLD,
        verbose=False
    )

    if not results:
        return "unknown", 0.0

    result = results[0]

    if result.probs is not None:

        index = int(result.probs.top1)

        confidence = float(result.probs.top1conf) * 100

        class_name = ROOT_CLASSES.get(index, "unknown")

        return class_name, confidence

    if result.boxes is not None and len(result.boxes) > 0:

        best_index = int(
            result.boxes.conf.argmax().item()
        )

        class_id = int(
            result.boxes.cls[best_index].item()
        )

        confidence = float(
            result.boxes.conf[best_index].item()
        ) * 100

        class_name = ROOT_CLASSES.get(class_id, "unknown")

        return class_name, confidence

    return "unknown", 0.0


# =========================================================
# SESSION STATE
# =========================================================

if "stage" not in st.session_state:
    st.session_state["stage"] = "upload"

if "language" not in st.session_state:
    st.session_state["language"] = "English"

if "input_mode" not in st.session_state:
    st.session_state["input_mode"] = None


# =========================================================
# LANGUAGE SELECTOR - TOP
# =========================================================

language = st.selectbox(
    "Language / زبان",
    ["English", "Urdu"],
    index=0 if st.session_state["language"] == "English" else 1
)

st.session_state["language"] = language

T = TEXT[language]


# =========================================================
# CUSTOM UI STYLING
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        font-size: 34px;
        font-weight: 750;
        margin-bottom: 8px;
    }

    .sub-title {
        text-align: center;
        font-size: 16px;
        margin-bottom: 25px;
        color: gray;
    }

    .stButton > button {
        width: 100%;
        min-height: 48px;
        border-radius: 10px;
        font-weight: 600;
    }

    .result-heading {
        font-size: 22px;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# UPLOAD PAGE
# =========================================================

if st.session_state["stage"] == "upload":

    st.markdown(
        f'<div class="main-title">{T["title"]}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="sub-title">{T["subtitle"]}</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(T["upload"], key="upload_button"):
            st.session_state["input_mode"] = "upload"

    with col2:

        if st.button(T["camera"], key="camera_button"):
            st.session_state["input_mode"] = "camera"

    if st.session_state["input_mode"] == "upload":

        uploaded_file = st.file_uploader(
            T["upload"],
            type=["jpg", "jpeg", "png", "webp"],
            key="image_uploader"
        )

        if uploaded_file is not None:

            if save_uploaded_image(uploaded_file):
                st.rerun()
            else:
                st.error("Invalid image file. Please upload a valid image.")

    elif st.session_state["input_mode"] == "camera":

        camera_image = st.camera_input(
            T["camera"],
            key="camera_capture"
        )

        if camera_image is not None:

            if save_uploaded_image(camera_image):
                st.rerun()
            else:
                st.error("Invalid camera image. Please capture again.")


# =========================================================
# IMAGE PREVIEW PAGE
# =========================================================

elif st.session_state["stage"] == "preview":

    st.title(T["title"])

    image_bytes = st.session_state.get("image_bytes")

    if not image_bytes:
        reset_application()
        st.rerun()

    image = get_image(image_bytes)

    st.subheader(T["preview"])

    st.image(
        image,
        use_container_width=True
    )

    if st.button(T["validate"], type="primary"):

        with st.spinner(T["validating"]):

            try:

                validator, _, _, _ = load_models()

                score, valid = validate_tomato(
                    image,
                    validator
                )

                st.session_state["validation_score"] = float(score)
                st.session_state["validation_done"] = True
                st.session_state["validation_accepted"] = bool(valid)
                st.session_state["validated_image_hash"] = (
                    st.session_state.get("image_hash")
                )

                if (
                    np.isfinite(score)
                    and score >= VALIDATION_THRESHOLD
                    and valid
                ):
                    st.session_state["stage"] = "part"
                else:
                    st.session_state["stage"] = "rejected"

                st.rerun()

            except Exception as e:

                st.error(f'{T["error"]} {str(e)}')


# =========================================================
# REJECTED IMAGE PAGE
# =========================================================

elif st.session_state["stage"] == "rejected":

    st.title(T["title"])

    image_bytes = st.session_state.get("image_bytes")

    if image_bytes:
        st.image(
            get_image(image_bytes),
            use_container_width=True
        )

    score = st.session_state.get("validation_score", 0.0)

    st.metric(
        T["score"],
        f"{score * 100:.2f}%"
    )

    st.error(T["invalid"])

    if st.button(T["new_image"], type="primary"):
        reset_application()
        st.rerun()


# =========================================================
# PLANT PART SELECTION PAGE
# =========================================================

elif st.session_state["stage"] == "part":

    image_bytes = st.session_state.get("image_bytes")

    score = st.session_state.get("validation_score", 0.0)

    validation_done = st.session_state.get(
        "validation_done", False
    )

    validation_accepted = st.session_state.get(
        "validation_accepted", False
    )

    current_hash = st.session_state.get("image_hash")

    validated_hash = st.session_state.get(
        "validated_image_hash"
    )

    if (
        not image_bytes
        or not validation_done
        or not validation_accepted
        or validated_hash != current_hash
        or score < VALIDATION_THRESHOLD
    ):

        st.session_state["stage"] = "rejected"
        st.rerun()

    st.title(T["title"])

    st.image(
        get_image(image_bytes),
        use_container_width=True
    )

    st.success(T["valid"])

    st.metric(
        T["score"],
        f"{score * 100:.2f}%"
    )

    st.subheader(T["part_question"])

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        if st.button(T["leaf"]):
            st.session_state["selected_part"] = "Leaf"
            st.session_state["stage"] = "detect"
            st.rerun()

    with col2:

        if st.button(T["fruit"]):
            st.session_state["selected_part"] = "Fruit"
            st.session_state["stage"] = "detect"
            st.rerun()

    with col3:

        if st.button(T["stem"], disabled=True):
            pass

    with col4:

        if st.button(T["root"]):
            st.session_state["selected_part"] = "Root"
            st.session_state["stage"] = "detect"
            st.rerun()

    st.info(T["stem_unavailable"])


# =========================================================
# DISEASE DETECTION PAGE
# =========================================================

elif st.session_state["stage"] == "detect":

    image_bytes = st.session_state.get("image_bytes")

    selected_part = st.session_state.get("selected_part")

    if not image_bytes or selected_part not in ["Leaf", "Fruit", "Root"]:

        st.session_state["stage"] = "part"
        st.rerun()

    st.title(T["title"])

    st.image(
        get_image(image_bytes),
        use_container_width=True
    )

    st.subheader(
        f'{T["part_question"]} {selected_part}'
    )

    if st.button(T["detect"], type="primary"):

        with st.spinner(T["detecting"]):

            try:

                _, leaf_model, fruit_model, root_model = load_models()

                image = get_image(image_bytes)

                if selected_part == "Leaf":

                    disease, confidence = classify_image(
                        image,
                        leaf_model,
                        LEAF_CLASSES,
                        use_preprocess=True
                    )

                elif selected_part == "Fruit":

                    disease, confidence = classify_image(
                        image,
                        fruit_model,
                        FRUIT_CLASSES,
                        use_preprocess=False
                    )

                else:

                    disease, confidence = classify_root(
                        image,
                        root_model
                    )

                st.session_state["disease_name"] = disease

                st.session_state["confidence"] = float(
                    confidence
                )

                st.session_state["prediction_reason"] = get_reason(
                    disease,
                    language
                )

                st.session_state["result_language"] = language

                st.session_state["stage"] = "result"

                st.rerun()

            except Exception as e:

                st.error(f'{T["error"]} {str(e)}')


# =========================================================
# FINAL RESULT PAGE
# =========================================================

elif st.session_state["stage"] == "result":

    disease = st.session_state.get(
        "disease_name",
        "unknown"
    )

    confidence = st.session_state.get(
        "confidence",
        0.0
    )

    result_language = st.session_state.get(
        "result_language",
        language
    )

    result_text = TEXT[result_language]

    reason = get_reason(
        disease,
        result_language
    )

    st.title(result_text["title"])

    st.markdown(
        f'**{result_text["disease"]}:** {display_name(disease)}'
    )

    st.markdown(
        f'**{result_text["confidence"]}:** {confidence:.2f}%'
    )

    st.markdown(
        f'**{result_text["reason"]}**'
    )

    st.write(reason)

    if st.button(result_text["new_image"], type="primary"):

        reset_application()
        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Tomato Disease Detection System | "
    "AI-Based Plant Disease Classification"
)
```
