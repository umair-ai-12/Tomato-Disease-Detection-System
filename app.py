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
        "language": "Language"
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
        "language": "زبان"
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
   
