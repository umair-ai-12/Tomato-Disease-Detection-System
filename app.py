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
    layout="centered",
    initial_sidebar_state="collapsed"
)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")

VALIDATION_THRESHOLD = 0.55
ROOT_CONFIDENCE_THRESHOLD = 0.25

APP_BUILD_ID = "TOMATO-PREMIUM-UI-2026-12-27"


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
        "valid": "Tomato Plant Image Accepted!",
        "invalid": "This is a Non-Tomato Image!",
        "invalid_sub": "Please upload a correct tomato plant image.",
        "score": "Validation Score",
        "part_question": "Which part of the tomato plant is shown in this image?",
        "leaf": "Leaf",
        "fruit": "Fruit",
        "stem": "Stem",
        "root": "Root",
        "stem_unavailable": "Stem disease detection is currently unavailable.",
        "continue": "Continue",
        "detect": "Detect Disease",
        "detecting": "Detecting Disease...",
        "wait": "Please wait while we analyze your image.",
        "disease": "Disease Name",
        "confidence": "Confidence Score",
        "reason": "Why does this disease occur?",
        "new_image": "Upload New Image",
        "try_again": "Try Again",
        "error": "Something went wrong while processing the image.",
        "healthy": "Healthy",
        "language": "Language",
        "back": "Back",
        "select_part": "Select Plant Part",
        "result": "Detection Result",
        "not_available": "This feature is not available yet."
    },

    "Urdu": {
        "title": "ٹماٹر کی بیماریوں کی شناخت کا نظام",
        "subtitle": "بیماری کی شناخت کے لیے ٹماٹر کے پودے کی تصویر اپلوڈ کریں یا کیمرے سے لیں۔",
        "upload": "تصویر اپلوڈ کریں",
        "camera": "کیمرہ",
        "preview": "اپلوڈ کی گئی تصویر",
        "validate": "تصویر کی تصدیق کریں",
        "validating": "تصویر کی تصدیق کی جا رہی ہے...",
        "valid": "ٹماٹر کے پودے کی تصویر قبول کر لی گئی!",
        "invalid": "یہ ٹماٹر کے پودے کی تصویر نہیں ہے!",
        "invalid_sub": "براہِ کرم ٹماٹر کے پودے کی درست تصویر اپلوڈ کریں۔",
        "score": "تصویر کی تصدیق کا اسکور",
        "part_question": "اس تصویر میں ٹماٹر کے پودے کا کون سا حصہ موجود ہے؟",
        "leaf": "پتا",
        "fruit": "پھل",
        "stem": "تنا",
        "root": "جڑ",
        "stem_unavailable": "تنے کی بیماریوں کی شناخت فی الحال دستیاب نہیں ہے۔",
        "continue": "آگے بڑھیں",
        "detect": "بیماری کی شناخت کریں",
        "detecting": "بیماری کی شناخت کی جا رہی ہے...",
        "wait": "براہِ کرم انتظار کریں، تصویر کا تجزیہ ہو رہا ہے۔",
        "disease": "بیماری کا نام",
        "confidence": "اعتماد کا اسکور",
        "reason": "یہ بیماری کیوں ہوتی ہے؟",
        "new_image": "نئی تصویر اپلوڈ کریں",
        "try_again": "دوبارہ کوشش کریں",
        "error": "تصویر پر کارروائی کرتے ہوئے مسئلہ پیش آیا۔",
        "healthy": "صحت مند",
        "language": "زبان",
        "back": "واپس",
        "select_part": "پودے کا حصہ منتخب کریں",
        "result": "شناخت کا نتیجہ",
        "not_available": "یہ سہولت ابھی دستیاب نہیں ہے۔"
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
        "English": "Caused by Verticillium fungi that infect the plant through roots and interfere with water transport.",
        "Urdu": "یہ بیماری Verticillium فنگس کی وجہ سے ہوتی ہے جو جڑوں کے ذریعے پودے میں داخل ہو کر پانی کی ترسیل کو متاثر کرتی ہے۔"
    }
}


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 5%, #e8f7ed 0, transparent 28%),
            linear-gradient(180deg, #f8fcf9 0%, #ffffff 55%, #f4faf5 100%);
    }

    #MainMenu, footer, header {
        visibility: hidden;
    }

    .block-container {
        max-width: 850px;
        padding-top: 1.2rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(135deg, #0b5737, #16834f);
        color: white;
        padding: 30px 24px;
        border-radius: 22px;
        text-align: center;
        box-shadow: 0 12px 30px rgba(10, 80, 48, 0.16);
        margin: 12px 0 22px 0;
    }

    .hero h1 {
        color: white;
        font-size: 30px;
        font-weight: 800;
        margin: 0 0 10px 0;
    }

    .hero p {
        color: #e5f6eb;
        font-size: 14px;
        margin: 0;
    }

    .section-card {
        background: white;
        border: 1px solid #e2eee5;
        border-radius: 18px;
        padding: 22px;
        box-shadow: 0 7px 22px rgba(22, 80, 45, 0.06);
        margin: 12px 0;
    }

    .section-heading {
        color: #145b39;
        font-size: 20px;
        font-weight: 750;
        text-align: center;
        margin-bottom: 8px;
    }

    .muted {
        color: #64756a;
        text-align: center;
        font-size: 13px;
    }

    div.stButton > button {
        width: 100%;
        min-height: 48px;
        border-radius: 12px;
        border: 1px solid #16834f;
        background: #16834f;
        color: white;
        font-weight: 700;
        transition: 0.2s ease;
    }

    div.stButton > button:hover {
        background: #0b5737;
        border-color: #0b5737;
        color: white;
    }

    div[data-testid="stFileUploader"] {
        background: white;
        border: 1px dashed #8bb99a;
        border-radius: 14px;
        padding: 12px;
    }

    div[data-testid="stCameraInput"] {
        background: white;
        border-radius: 14px;
        padding: 10px;
    }

    .success-card {
        background: #eaf8ef;
        border: 1px solid #b9e4c6;
        color: #145b39;
        border-radius: 14px;
        padding: 17px;
        text-align: center;
        font-weight: 700;
        margin: 12px 0;
    }

    .error-card {
        background: #fff0ef;
        border: 1px solid #f2c5c1;
        color: #a32d26;
        border-radius: 14px;
        padding: 17px;
        text-align: center;
        font-weight: 700;
        margin: 12px 0;
    }

    .result-card {
        background: white;
        border: 1px solid #dcebe0;
        border-radius: 18px;
        padding: 22px;
        text-align: center;
        box-shadow: 0 8px 25px rgba(22, 80, 45, 0.07);
        margin: 15px 0;
    }

    .result-name {
        color: #145b39;
        font-size: 26px;
        font-weight: 800;
        margin: 8px 0;
    }

    .confidence-number {
        color: #16834f;
        font-size: 34px;
        font-weight: 800;
    }

    .reason-card {
        background: #f0f8f2;
        border-left: 4px solid #16834f;
        border-radius: 10px;
        padding: 17px;
        color: #30483a;
        margin: 12px 0;
        line-height: 1.7;
    }

    .footer {
        color: #7b8a80;
        font-size: 12px;
        text-align: center;
        padding-top: 12px;
    }

    div[data-testid="stImage"] img {
        border-radius: 16px;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# SESSION STATE
# =========================================================

DEFAULTS = {
    "page": "home",
    "language": "English",
    "image_bytes": None,
    "image_hash": None,
    "validation_score": None,
    "validation_done": False,
    "validation_accepted": False,
    "selected_part": None,
    "result": None,
    "upload_key": 0
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# LANGUAGE SELECTOR
# =========================================================

language_col1, language_col2 = st.columns([3, 1])

with language_col2:
    st.selectbox(
        "Language",
        ["English", "Urdu"],
        key="language"
    )

lang = st.session_state.language
T = TEXT[lang]


# =========================================================
# HEADER
# =========================================================

st.markdown(
    f"""
    <div class="hero">
        <h1>🍅 {T['title']}</h1>
        <p>{T['subtitle']}</p>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def reset_app():
    st.session_state.page = "home"
    st.session_state.image_bytes = None
    st.session_state.image_hash = None
    st.session_state.validation_score = None
    st.session_state.validation_done = False
    st.session_state.validation_accepted = False
    st.session_state.selected_part = None
    st.session_state.result = None
    st.session_state.upload_key += 1


def get_image_hash(image_bytes):
    return hashlib.sha256(image_bytes).hexdigest()


def get_pil_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return image


def prepare_mobilenet_image(image, size=(224, 224)):
    image = image.resize(size)
    array = np.array(image, dtype=np.float32)
    array = np.expand_dims(array, axis=0)
    return preprocess_input(array)


def prepare_scaled_image(image, size=(224, 224)):
    image = image.resize(size)
    array = np.array(image, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=0)
    return array


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_validator():
    path = os.path.join(MODEL_DIR, "binary_validator_best.keras")
    return tf.keras.models.load_model(path, compile=False)


@st.cache_resource
def load_leaf_model():
    path = os.path.join(MODEL_DIR, "tomato_mobilenetv2_phase1_final.keras")
    return tf.keras.models.load_model(path, compile=False)


@st.cache_resource
def load_fruit_model():
    path = os.path.join(MODEL_DIR, "fruit_best_model.keras")
    return tf.keras.models.load_model(path, compile=False)


@st.cache_resource
def load_root_model():
    path = os.path.join(MODEL_DIR, "root_best.pt")
    return YOLO(path)


# =========================================================
# IMAGE VALIDATION
# =========================================================

def validate_tomato_image(image):
    model = load_validator()

    processed = prepare_mobilenet_image(image)
    prediction = model.predict(processed, verbose=0)

    score = float(np.array(prediction).reshape(-1)[0])

    accepted = score >= VALIDATION_THRESHOLD

    return score, accepted


# =========================================================
# LEAF CLASSIFICATION
# =========================================================

def predict_leaf(image):
    model = load_leaf_model()

    processed = prepare_mobilenet_image(image)
    prediction = model.predict(processed, verbose=0)

    probabilities = np.array(prediction).reshape(-1)

    if len(probabilities) != len(LEAF_CLASSES):
        raise ValueError(
            f"Leaf model returned {len(probabilities)} outputs, "
            f"but {len(LEAF_CLASSES)} classes are configured."
        )

    index = int(np.argmax(probabilities))

    return (
        LEAF_CLASSES[index],
        float(probabilities[index]) * 100
    )


# =========================================================
# FRUIT CLASSIFICATION
# =========================================================

def predict_fruit(image):
    model = load_fruit_model()

    processed = prepare_scaled_image(image)
    prediction = model.predict(processed, verbose=0)

    probabilities = np.array(prediction).reshape(-1)

    if len(probabilities) != len(FRUIT_CLASSES):
        raise ValueError(
            f"Fruit model returned {len(probabilities)} outputs, "
            f"but {len(FRUIT_CLASSES)} classes are configured."
        )

    index = int(np.argmax(probabilities))

    return (
        FRUIT_CLASSES[index],
        float(probabilities[index]) * 100
    )


# =========================================================
# ROOT CLASSIFICATION
# =========================================================

def predict_root(image):
    model = load_root_model()

    results = model.predict(
        source=image,
        conf=ROOT_CONFIDENCE_THRESHOLD,
        verbose=False
    )

    if not results or results[0].probs is None:
        return "unknown", 0.0

    probabilities = results[0].probs.data.cpu().numpy()

    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index]) * 100

    disease = ROOT_CLASSES.get(index, "unknown")

    return disease, confidence


# =========================================================
# REASON LOOKUP
# =========================================================

def get_reason(disease):
    reason_data = REASONS.get(disease)

    if reason_data:
        return reason_data.get(lang, reason_data.get("English", ""))

    if lang == "Urdu":
        return "اس بیماری کی وجہ سے متعلق معلومات فی الحال دستیاب نہیں ہیں۔"

    return "Information about the cause of this condition is currently unavailable."


# =========================================================
# HOME PAGE
# =========================================================

if st.session_state.page == "home":

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-heading">🌱 {T['upload']} / {T['camera']}</div>
            <div class="muted">{T['subtitle']}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    upload_col, camera_col = st.columns(2)

    with upload_col:
        st.markdown("### 📁 " + T["upload"])

        uploaded_file = st.file_uploader(
            T["upload"],
            type=["jpg", "jpeg", "png"],
            key=f"upload_{st.session_state.upload_key}",
            label_visibility="collapsed"
        )

        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()

            st.session_state.image_bytes = image_bytes
            st.session_state.image_hash = get_image_hash(image_bytes)
            st.session_state.validation_done = False
            st.session_state.validation_accepted = False
            st.session_state.selected_part = None
            st.session_state.result = None
            st.session_state.page = "preview"
            st.rerun()

    with camera_col:
        st.markdown("### 📷 " + T["camera"])

        camera_file = st.camera_input(
            T["camera"],
            key="camera_input"
        )

        if camera_file is not None:
            image_bytes = camera_file.getvalue()

            st.session_state.image_bytes = image_bytes
            st.session_state.image_hash = get_image_hash(image_bytes)
            st.session_state.validation_done = False
            st.session_state.validation_accepted = False
            st.session_state.selected_part = None
            st.session_state.result = None
            st.session_state.page = "preview"
            st.rerun()


# =========================================================
# IMAGE PREVIEW AND VALIDATION PAGE
# =========================================================

elif st.session_state.page == "preview":

    st.markdown(
        f'<div class="section-heading">{T["preview"]}</div>',
        unsafe_allow_html=True
    )

    image = get_pil_image(st.session_state.image_bytes)

    st.image(image, use_container_width=True)

    if st.button(T["validate"], use_container_width=True):

        with st.spinner(T["validating"]):
            try:
                score, accepted = validate_tomato_image(image)

                st.session_state.validation_score = score
                st.session_state.validation_done = True
                st.session_state.validation_accepted = accepted

                if accepted:
                    st.session_state.page = "parts"
                else:
                    st.session_state.page = "rejected"

                st.rerun()

            except Exception as e:
                st.error(f"{T['error']} {str(e)}")

    if st.button(T["back"], key="preview_back"):
        reset_app()
        st.rerun()


# =========================================================
# REJECTED IMAGE PAGE
# =========================================================

elif st.session_state.page == "rejected":

    image = get_pil_image(st.session_state.image_bytes)

    st.image(image, use_container_width=True)

    st.markdown(
        f"""
        <div class="error-card">
            ❌ {T['invalid']}<br><br>
            {T['invalid_sub']}
        </div>
        """,
        unsafe_allow_html=True
    )

    score = st.session_state.validation_score

    if score is not None:
        st.metric(T["score"], f"{score * 100:.2f}%")

    if st.button(T["try_again"], use_container_width=True):
        reset_app()
        st.rerun()


# =========================================================
# PLANT PART SELECTION PAGE
# =========================================================

elif st.session_state.page == "parts":

    image = get_pil_image(st.session_state.image_bytes)

    st.image(image, use_container_width=True)

    st.markdown(
        f"""
        <div class="success-card">
            ✅ {T['valid']}
        </div>
        """,
        unsafe_allow_html=True
    )

    score = st.session_state.validation_score

    if score is not None:
        st.metric(T["score"], f"{score * 100:.2f}%")

    st.markdown(
        f'<div class="section-heading">{T["part_question"]}</div>',
        unsafe_allow_html=True
    )

    part_col1, part_col2 = st.columns(2)

    with part_col1:
        if st.button("🍃 " + T["leaf"], use_container_width=True):
            st.session_state.selected_part = "Leaf"
            st.session_state.page = "detect"
            st.rerun()

        if st.button("🍅 " + T["fruit"], use_container_width=True):
            st.session_state.selected_part = "Fruit"
            st.session_state.page = "detect"
            st.rerun()

    with part_col2:
        if st.button("🌿 " + T["stem"], use_container_width=True):
            st.warning(T["stem_unavailable"])

        if st.button("🌱 " + T["root"], use_container_width=True):
            st.session_state.selected_part = "Root"
            st.session_state.page = "detect"
            st.rerun()

    if st.button(T["new_image"], use_container_width=True):
        reset_app()
        st.rerun()


# =========================================================
# DISEASE DETECTION PAGE
# =========================================================

elif st.session_state.page == "detect":

    image = get_pil_image(st.session_state.image_bytes)

    st.image(image, use_container_width=True)

    selected_part = st.session_state.selected_part

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-heading">
                {T['select_part']}: {selected_part}
            </div>
            <div class="muted">
                {T['wait']}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(T["detect"], use_container_width=True):

        with st.spinner(T["detecting"]):

            try:
                if selected_part == "Leaf":
                    disease, confidence = predict_leaf(image)

                elif selected_part == "Fruit":
                    disease, confidence = predict_fruit(image)

                elif selected_part == "Root":
                    disease, confidence = predict_root(image)

                else:
                    raise ValueError("Invalid plant part selected.")

                st.session_state.result = {
                    "disease": disease,
                    "confidence": confidence,
                    "part": selected_part
                }

                st.session_state.page = "result"
                st.rerun()

            except Exception as e:
                st.error(f"{T['error']} {str(e)}")

    if st.button(T["back"], key="detect_back"):
        st.session_state.page = "parts"
        st.rerun()


# =========================================================
# FINAL RESULT PAGE
# =========================================================

elif st.session_state.page == "result":

    result = st.session_state.result

    if result is None:
        st.session_state.page = "home"
        st.rerun()

    disease = result["disease"]
    confidence = result["confidence"]
    display_name = DISPLAY_NAMES.get(disease, disease)
    reason = get_reason(disease)

    image = get_pil_image(st.session_state.image_bytes)

    st.image(image, use_container_width=True)

    st.markdown(
        f"""
        <div class="result-card">
            <div class="section-heading">🎯 {T['result']}</div>
            <p>{result['part']}</p>
            <div class="muted">{T['disease']}</div>
            <div class="result-name">{display_name}</div>
            <div class="muted">{T['confidence']}</div>
            <div class="confidence-number">{confidence:.2f}%</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.progress(
        min(max(confidence / 100, 0.0), 1.0)
    )

    st.markdown(
        f"""
        <div class="section-heading">
            ℹ️ {T['reason']}
        </div>
        <div class="reason-card">
            {reason}
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(T["new_image"], use_container_width=True):
        reset_app()
        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Tomato Disease Detection System | "
    "AI-Based Plant Disease Classification"
)

st.markdown(
    f'<div class="footer">Build: {APP_BUILD_ID}</div>',
    unsafe_allow_html=True
)
```
