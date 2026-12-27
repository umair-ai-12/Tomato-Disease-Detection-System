import os
import io
import hashlib
import urllib.request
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

APP_BUILD_ID = "TOMATO-PREMIUM-UI-2026-12-27-V4"


# =========================================================
# BACKGROUND IMAGES
# =========================================================

BACKGROUNDS = {
    "home": "https://loremflickr.com/1600/1000/tomato,plant",
    "preview": "https://loremflickr.com/1600/1000/tomato,leaves",
    "rejected": "https://loremflickr.com/1600/1000/tomato,plant",
    "parts": "https://loremflickr.com/1600/1000/tomato,garden",
    "detect": "https://loremflickr.com/1600/1000/tomato,leaves",
    "result": "https://loremflickr.com/1600/1000/tomato,fruit"
}

PART_IMAGES = {
    "Leaf": "https://loremflickr.com/700/450/tomato,leaf",
    "Fruit": "https://loremflickr.com/700/450/tomato,fruit",
    "Root": "https://loremflickr.com/700/450/tomato,roots",
    "Stem": "https://loremflickr.com/700/450/tomato,stem"
}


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
        "subtitle": "AI-Powered Plant Disease Detection",
        "home_description": "Upload or capture a tomato plant image to detect diseases.",
        "upload": "Upload Image",
        "camera": "Open Camera",
        "preview": "Image Validation",
        "validate": "Validate Image",
        "validating": "Validating image...",
        "valid": "Tomato Plant Image Accepted!",
        "invalid": "This is a Non-Tomato Image!",
        "invalid_sub": "Please upload a correct tomato plant image.",
        "score": "Validation Score",
        "part_question": "Select Plant Part",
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
        "reason": "What is this disease?",
        "new_image": "Analyze Another Image",
        "try_again": "Try Again",
        "error": "Something went wrong while processing the image.",
        "healthy": "Healthy",
        "language": "Language",
        "back": "Back",
        "select_part": "Selected Plant Part",
        "result": "Detection Result",
        "not_available": "This feature is not available yet.",
        "change_image": "Change Image",
        "upload_help": "Select a tomato plant image from your device",
        "camera_help": "Capture a tomato plant image directly",
        "choose": "Choose this plant part",
        "accepted": "Image successfully validated",
        "rejected": "Image validation failed",
        "unknown": "Unknown condition"
    },

    "Urdu": {
        "title": "ٹماٹر کی بیماریوں کی شناخت کا نظام",
        "subtitle": "مصنوعی ذہانت سے پودوں کی بیماریوں کی شناخت",
        "home_description": "ٹماٹر کے پودے کی تصویر اپلوڈ کریں یا کیمرے سے لیں۔",
        "upload": "تصویر اپلوڈ کریں",
        "camera": "کیمرہ کھولیں",
        "preview": "تصویر کی تصدیق",
        "validate": "تصویر کی تصدیق کریں",
        "validating": "تصویر کی تصدیق کی جا رہی ہے...",
        "valid": "ٹماٹر کے پودے کی تصویر قبول کر لی گئی!",
        "invalid": "یہ ٹماٹر کے پودے کی تصویر نہیں ہے!",
        "invalid_sub": "براہِ کرم ٹماٹر کے پودے کی درست تصویر اپلوڈ کریں۔",
        "score": "تصویر کی تصدیق کا اسکور",
        "part_question": "پودے کا حصہ منتخب کریں",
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
        "reason": "یہ بیماری کیا ہے؟",
        "new_image": "نئی تصویر کا تجزیہ کریں",
        "try_again": "دوبارہ کوشش کریں",
        "error": "تصویر پر کارروائی کرتے ہوئے مسئلہ پیش آیا۔",
        "healthy": "صحت مند",
        "language": "زبان",
        "back": "واپس",
        "select_part": "منتخب کردہ حصہ",
        "result": "شناخت کا نتیجہ",
        "not_available": "یہ سہولت ابھی دستیاب نہیں ہے۔",
        "change_image": "تصویر تبدیل کریں",
        "upload_help": "اپنے آلے سے ٹماٹر کے پودے کی تصویر منتخب کریں",
        "camera_help": "براہِ راست ٹماٹر کے پودے کی تصویر لیں",
        "choose": "یہ حصہ منتخب کریں",
        "accepted": "تصویر کی تصدیق کامیاب",
        "rejected": "تصویر کی تصدیق ناکام",
        "unknown": "نامعلوم کیفیت"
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
    "upload_key": 0,
    "show_camera": False
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# LANGUAGE SELECTOR
# =========================================================

lang_col1, lang_col2 = st.columns([3, 1])

with lang_col2:
    st.selectbox(
        "Language / زبان",
        ["English", "Urdu"],
        key="language"
    )

lang = st.session_state.language
T = TEXT[lang]

page = st.session_state.page

if page in ["parts", "detect", "result"]:
    background_url = PART_IMAGES.get(
        st.session_state.selected_part,
        BACKGROUNDS.get(page, BACKGROUNDS["home"])
    )
else:
    background_url = BACKGROUNDS.get(page, BACKGROUNDS["home"])


# =========================================================
# CUSTOM PREMIUM CSS
# =========================================================

st.markdown(f"""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {{
    --neon: #00F58A;
    --green: #00B967;
    --red: #FF263F;
    --dark: #030B09;
    --panel: rgba(3, 18, 14, 0.91);
    --text: #F7FFF9;
}}

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background:
        linear-gradient(
            90deg,
            rgba(0, 8, 6, 0.91),
            rgba(0, 12, 9, 0.78),
            rgba(0, 7, 6, 0.92)
        ),
        url("{background_url}");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    background-repeat: no-repeat;
}}

#MainMenu, footer, header {{
    visibility: hidden;
}}

.block-container {{
    max-width: 1050px;
    padding-top: 1.1rem;
    padding-bottom: 2.5rem;
}}

h1, h2, h3, p, label, span {{
    color: var(--text);
}}

div[data-testid="stSelectbox"] label {{
    color: #D7FFE8 !important;
    font-weight: 700;
}}

div[data-testid="stSelectbox"] > div > div {{
    background: rgba(0, 18, 13, 0.95);
    border: 1px solid #00C978;
    border-radius: 14px;
    color: white;
}}

.hero {{
    text-align: center;
    padding: 32px 18px;
    margin: 12px 0 25px 0;
    border-radius: 24px;
    border: 1px solid rgba(0, 245, 138, 0.6);
    background: linear-gradient(135deg, rgba(0,25,17,.91), rgba(0,9,7,.86));
    box-shadow: 0 0 28px rgba(0,255,128,.15);
}}

.hero h1 {{
    font-size: clamp(26px, 5vw, 43px);
    line-height: 1.2;
    font-weight: 900;
    color: #FFFFFF;
    margin: 10px 0;
}}

.hero h1 span {{
    color: var(--neon);
}}

.hero p {{
    font-size: 14px;
    color: #C7E9D5;
}}

.hero-chip {{
    display: inline-block;
    color: #00F58A;
    border: 1px solid rgba(0,245,138,.5);
    background: rgba(0,100,55,.22);
    padding: 8px 18px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
}}

.section-card {{
    background: rgba(0,15,11,.91);
    border: 1px solid rgba(0,245,138,.55);
    border-radius: 20px;
    padding: 22px;
    margin: 16px 0;
    box-shadow: 0 0 22px rgba(0,245,138,.09);
}}

.section-heading {{
    font-size: 23px;
    font-weight: 850;
    color: #FFFFFF;
    text-align: center;
    margin: 8px 0 12px 0;
}}

.muted {{
    color: #BDD0C5;
    text-align: center;
    font-size: 13px;
}}

.upload-card {{
    background: linear-gradient(145deg, rgba(0,70,42,.92), rgba(0,13,10,.96));
    border: 2px solid #00EF87;
    border-radius: 23px;
    padding: 20px 16px;
    min-height: 175px;
    text-align: center;
}}

.camera-card {{
    background: linear-gradient(145deg, rgba(105,0,20,.88), rgba(20,0,8,.97));
    border: 2px solid #FF2845;
    border-radius: 23px;
    padding: 20px 16px;
    min-height: 175px;
    text-align: center;
}}

.card-icon {{
    font-size: 48px;
    margin-bottom: 7px;
}}

.card-title {{
    color: white;
    font-size: 21px;
    font-weight: 850;
}}

.card-description {{
    color: #D3E5DB;
    font-size: 12px;
    margin-top: 8px;
}}

div.stButton > button {{
    width: 100%;
    min-height: 49px;
    border-radius: 15px;
    background: linear-gradient(110deg, #00C86A, #00F58A);
    border: 1px solid #00FF91;
    color: #00170B;
    font-size: 15px;
    font-weight: 850;
    box-shadow: 0 0 16px rgba(0,245,138,.19);
}}

div.stButton > button:hover {{
    background: linear-gradient(110deg, #00F58A, #00B967);
    color: #00170B;
    border-color: white;
}}

div[data-testid="stFileUploader"] {{
    background: rgba(0,20,14,.95);
    border: 2px solid #00D978;
    border-radius: 15px;
    padding: 9px;
}}

div[data-testid="stFileUploaderDropzone"] {{
    background: transparent !important;
    border: none !important;
    min-height: 55px;
    padding: 5px !important;
}}

div[data-testid="stFileUploaderDropzoneInstructions"],
div[data-testid="stFileUploaderDropzone"] small,
div[data-testid="stFileUploaderDropzone"] span,
div[data-testid="stFileUploaderDropzone"] p {{
    display: none !important;
}}

div[data-testid="stFileUploaderDropzone"] button {{
    background: linear-gradient(110deg, #00C86A, #00F58A) !important;
    border: none !important;
    border-radius: 12px !important;
    width: 100% !important;
    min-height: 45px !important;
    color: #00170B !important;
    font-weight: 850 !important;
}}

div[data-testid="stCameraInput"] {{
    background: rgba(10,0,5,.9);
    border: 2px solid #FF2845;
    border-radius: 16px;
    padding: 12px;
}}

div[data-testid="stCameraInput"] button {{
    background: linear-gradient(110deg, #D9002B, #FF2845) !important;
    border: 1px solid #FF5268 !important;
    border-radius: 12px !important;
    color: white !important;
    font-weight: 800 !important;
}}

div[data-testid="stImage"] img {{
    border-radius: 19px;
    border: 1px solid rgba(0,245,138,.55);
    box-shadow: 0 0 23px rgba(0,245,138,.15);
}}

.status-success {{
    background: rgba(0,95,50,.86);
    border: 1px solid #00F58A;
    color: white;
    border-radius: 16px;
    padding: 18px;
    text-align: center;
    font-size: 17px;
    font-weight: 800;
    margin: 14px 0;
}}

.status-error {{
    background: rgba(100,0,17,.88);
    border: 1px solid #FF334F;
    color: white;
    border-radius: 16px;
    padding: 18px;
    text-align: center;
    font-size: 17px;
    font-weight: 800;
    margin: 14px 0;
}}

.part-card {{
    background: rgba(0,15,11,.92);
    border: 1px solid rgba(0,245,138,.75);
    border-radius: 17px;
    overflow: hidden;
    text-align: center;
    margin-bottom: 10px;
}}

.part-card-title {{
    padding: 12px 5px;
    color: white;
    font-size: 18px;
    font-weight: 850;
}}

.result-panel {{
    background: rgba(0,13,10,.95);
    border: 1px solid rgba(0,245,138,.75);
    border-radius: 18px;
    padding: 17px;
    margin-bottom: 13px;
    min-height: 110px;
    box-shadow: 0 0 17px rgba(0,245,138,.10);
}}

.result-panel-title {{
    color: #C9E5D6;
    font-size: 13px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 12px;
}}

.result-disease-name {{
    color: #00F58A;
    font-size: clamp(19px, 3vw, 26px);
    font-weight: 900;
    text-align: center;
    overflow-wrap: anywhere;
}}

.confidence-circle {{
    width: 126px;
    height: 126px;
    margin: 5px auto 8px auto;
    border-radius: 50%;
    background: conic-gradient(
        #00F58A var(--score),
        rgba(255,255,255,.12) var(--score)
    );
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 22px rgba(0,245,138,.20);
}}

.confidence-inner {{
    width: 104px;
    height: 104px;
    border-radius: 50%;
    background: #061A12;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}}

.confidence-number {{
    color: #00F58A;
    font-size: 27px;
    font-weight: 900;
}}

.confidence-caption {{
    color: #BBD5C7;
    font-size: 10px;
}}

.reason-card {{
    background: rgba(3,18,14,.95);
    border: 1px solid rgba(255,204,0,.65);
    border-left: 5px solid #FFD42A;
    border-radius: 15px;
    padding: 19px;
    color: #F4F7F5;
    line-height: 1.85;
    margin: 15px 0;
}}

.reason-title {{
    color: #FFD42A;
    font-size: 17px;
    font-weight: 850;
    margin-bottom: 8px;
}}

.footer {{
    color: #9AB8A7;
    font-size: 12px;
    text-align: center;
    padding: 12px 0;
}}

div[data-testid="stMetric"] {{
    background: rgba(0,22,15,.9);
    border: 1px solid #00C978;
    border-radius: 14px;
    padding: 12px;
}}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
    color: #00F58A !important;
}}

hr {{
    border-color: rgba(0,245,138,.3);
}}

</style>
""", unsafe_allow_html=True)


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
    st.session_state.show_camera = False
    st.session_state.upload_key += 1


def get_image_hash(image_bytes):
    return hashlib.sha256(image_bytes).hexdigest()


def get_pil_image(image_bytes):
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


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


def set_new_image(image_bytes):
    st.session_state.image_bytes = image_bytes
    st.session_state.image_hash = get_image_hash(image_bytes)
    st.session_state.validation_score = None
    st.session_state.validation_done = False
    st.session_state.validation_accepted = False
    st.session_state.selected_part = None
    st.session_state.result = None
    st.session_state.show_camera = False
    st.session_state.page = "preview"


def get_reason(disease):
    reason_data = REASONS.get(disease)

    if reason_data:
        return reason_data.get(lang, reason_data.get("English", ""))

    if lang == "Urdu":
        return "اس بیماری کی وجہ سے متعلق معلومات فی الحال دستیاب نہیں ہیں۔"

    return "Information about the cause of this condition is currently unavailable."


def show_header():
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-chip">✦ AI POWERED PLANT HEALTH ANALYSIS ✦</div>
            <h1>🍅 Tomato <span>Disease</span><br>Detection System</h1>
            <p>{T['subtitle']}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# PART IMAGE LOADER
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def load_part_image(image_url):
    """
    Download the plant-part image on the Streamlit server.
    Displaying downloaded image bytes with st.image avoids
    browser-side loading problems with external HTML img tags.
    """
    request = urllib.request.Request(
        image_url,
        headers={
            "User-Agent": "Mozilla/5.0"
        }
    )

    with urllib.request.urlopen(request, timeout=20) as response:
        image_bytes = response.read()

    # Verify that the downloaded content is a valid image.
    Image.open(io.BytesIO(image_bytes)).verify()

    return image_bytes


def show_part_card(part, emoji, description):
    image_url = PART_IMAGES[part]

    st.markdown('<div class="part-card">', unsafe_allow_html=True)

    try:
        image_bytes = load_part_image(image_url)
        st.image(
            image_bytes,
            use_container_width=True
        )
    except Exception:
        st.warning(f"Unable to load {part} image. Please check your internet connection.")

    st.markdown(
        f"""
        <div class="part-card-title">
            {emoji} {part}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('</div>', unsafe_allow_html=True)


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
# HEADER
# =========================================================

show_header()


# =========================================================
# HOME PAGE
# =========================================================

if st.session_state.page == "home":

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-heading">🌱 Get Started</div>
            <div class="muted">{T['home_description']}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    upload_col, camera_col = st.columns(2, gap="large")

    with upload_col:

        st.markdown(
            f"""
            <div class="upload-card">
                <div class="card-icon">🖼️</div>
                <div class="card-title">{T['upload']}</div>
                <div class="card-description">{T['upload_help']}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Upload Image",
            type=["jpg", "jpeg", "png"],
            key=f"upload_{st.session_state.upload_key}",
            label_visibility="collapsed"
        )

        if uploaded_file is not None:
            try:
                image_bytes = uploaded_file.getvalue()
                get_pil_image(image_bytes)
                set_new_image(image_bytes)
                st.rerun()
            except Exception:
                st.error("Invalid image file. Please select a valid image.")

    with camera_col:

        st.markdown(
            f"""
            <div class="camera-card">
                <div class="card-icon">📷</div>
                <div class="card-title">{T['camera']}</div>
                <div class="card-description">{T['camera_help']}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if not st.session_state.show_camera:

            if st.button(
                "📷 " + T["camera"],
                key="open_camera_button",
                use_container_width=True
            ):
                st.session_state.show_camera = True
                st.rerun()

        else:

            if st.button("✖ Close Camera", key="close_camera_button"):
                st.session_state.show_camera = False
                st.rerun()

            camera_file = st.camera_input(
                "Capture Tomato Image",
                key="camera_input",
                label_visibility="collapsed"
            )

            if camera_file is not None:
                try:
                    image_bytes = camera_file.getvalue()
                    get_pil_image(image_bytes)
                    set_new_image(image_bytes)
                    st.rerun()
                except Exception:
                    st.error("Unable to read camera image.")

    st.markdown(
        """
        <div class="footer">
            🌿 Healthy Plants &nbsp; • &nbsp;
            Better Harvest &nbsp; • &nbsp;
            A Greener Future
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# IMAGE PREVIEW AND VALIDATION PAGE
# =========================================================

elif st.session_state.page == "preview":

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-heading">🛡️ {T['preview']}</div>
            <div class="muted">Review your image before validation</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    image = get_pil_image(st.session_state.image_bytes)
    st.image(image, use_container_width=True)

    if st.button("🛡️ " + T["validate"], use_container_width=True):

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

    if st.button("← " + T["back"], key="preview_back"):
        reset_app()
        st.rerun()


# =========================================================
# REJECTED IMAGE PAGE
# =========================================================

elif st.session_state.page == "rejected":

    image = get_pil_image(st.session_state.image_bytes)

    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">⚠️ Image Not Accepted</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.image(image, use_container_width=True)

    st.markdown(
        f"""
        <div class="status-error">
            ❌ {T['invalid']}<br><br>
            {T['invalid_sub']}
        </div>
        """,
        unsafe_allow_html=True
    )

    score = st.session_state.validation_score

    if score is not None:
        st.metric(T["score"], f"{score * 100:.2f}%")

    if st.button("🔄 " + T["try_again"], use_container_width=True):
        reset_app()
        st.rerun()


# =========================================================
# PLANT PART SELECTION PAGE
# =========================================================

elif st.session_state.page == "parts":

    image = get_pil_image(st.session_state.image_bytes)

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-heading">🌿 {T['valid']}</div>
            <div class="muted">Your tomato plant image has passed validation</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.image(image, use_container_width=True)

    score = st.session_state.validation_score

    if score is not None:
        st.metric(T["score"], f"{score * 100:.2f}%")

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-heading">🌱 {T['part_question']}</div>
            <div class="muted">Choose the plant part you want to analyze</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    part_col1, part_col2 = st.columns(2, gap="large")

    with part_col1:

        show_part_card("Leaf", "🍃", "Tomato leaf")

        if st.button("🍃 " + T["leaf"], key="leaf_select"):
            st.session_state.selected_part = "Leaf"
            st.session_state.page = "detect"
            st.rerun()

        show_part_card("Fruit", "🍅", "Tomato fruit")

        if st.button("🍅 " + T["fruit"], key="fruit_select"):
            st.session_state.selected_part = "Fruit"
            st.session_state.page = "detect"
            st.rerun()

    with part_col2:

        show_part_card("Root", "🌱", "Tomato roots")

        if st.button("🌱 " + T["root"], key="root_select"):
            st.session_state.selected_part = "Root"
            st.session_state.page = "detect"
            st.rerun()

        show_part_card("Stem", "🌿", "Tomato stem")

        if st.button("🌿 " + T["stem"], key="stem_select"):
            st.warning(T["stem_unavailable"])

    if st.button("🔄 " + T["new_image"], use_container_width=True):
        reset_app()
        st.rerun()


# =========================================================
# DISEASE DETECTION PAGE
# =========================================================

elif st.session_state.page == "detect":

    image = get_pil_image(st.session_state.image_bytes)
    selected_part = st.session_state.selected_part

    part_emoji = {
        "Leaf": "🍃",
        "Fruit": "🍅",
        "Root": "🌱",
        "Stem": "🌿"
    }.get(selected_part, "🌱")

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-heading">
                {part_emoji} {T['select_part']}: {selected_part}
            </div>
            <div class="muted">{T['wait']}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.image(image, use_container_width=True)

    if st.button("🔬 " + T["detect"], use_container_width=True):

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

    if st.button("← " + T["back"], key="detect_back"):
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
        st.stop()

    disease = result["disease"]
    confidence = float(result["confidence"])
    display_name = DISPLAY_NAMES.get(disease, disease)
    reason = get_reason(disease)

    image = get_pil_image(st.session_state.image_bytes)

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-heading">🎯 {T['result']}</div>
            <div class="muted">{result['part']} Analysis Completed</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    image_col, result_col = st.columns([1, 1], gap="large")

    with image_col:

        st.markdown(
            '<div class="result-panel-title">🖼️ Image</div>',
            unsafe_allow_html=True
        )

        st.image(image, use_container_width=True)

    with result_col:

        st.markdown(
            f"""
            <div class="result-panel">
                <div class="result-panel-title">🔬 {T['disease']}</div>
                <div class="result-disease-name">{display_name}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        safe_confidence = min(max(confidence, 0.0), 100.0)

        st.markdown(
            f"""
            <div class="result-panel">
                <div class="result-panel-title">📊 {T['confidence']}</div>
                <div class="confidence-circle"
                     style="--score: {safe_confidence}%;">
                    <div class="confidence-inner">
                        <div class="confidence-number">{confidence:.2f}%</div>
                        <div class="confidence-caption">Confidence</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-panel">
                <div class="result-panel-title">💡 {T['reason']}</div>
                <div style="
                    color:#E8F7EE;
                    font-size:13px;
                    line-height:1.8;
                    text-align:center;
                ">
                    {reason}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    if st.button("🔄 " + T["new_image"], use_container_width=True):
        reset_app()
        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        🍅 Tomato Disease Detection System<br>
        AI-Based Plant Disease Classification<br>
        Healthy Plants • Better Harvest • A Greener Future
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(f"Build: {APP_BUILD_ID}")
