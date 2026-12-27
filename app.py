
import os
import hashlib
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from ultralytics import YOLO

st.set_page_config(
    page_title="Tomato Disease Detection",
    page_icon="🍅",
    layout="centered"
)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")

LEAF_CLASSES = [
    "Bacterial Spot", "Early Blight", "Healthy", "Late Blight",
    "Leaf Miner Damage", "Leaf Mold", "Powdery Mildew",
    "Septoria Leaf Spot", "Spider Mites", "Target Spot",
    "Tomato Mosaic Virus", "Tomato Yellow Leaf Curl Virus",
    "Whitefly Damage"
]

FRUIT_CLASSES = [
    "Anthracnose", "Blossom_end_rot", "Cracking", "Early_Blight",
    "Fruitworm", "Healthy", "Late_Blight", "Mold"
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

TEXT = {
    "English": {
        "subtitle": "AI-powered tomato plant disease analysis",
        "upload": "Upload a tomato plant image",
        "camera": "Or take a photo using your camera",
        "validate": "Validate Image",
        "valid": "Tomato plant image accepted.",
        "invalid": "Invalid image. Please upload a tomato plant image.",
        "part": "Which part of the tomato plant is shown?",
        "leaf": "Leaf", "fruit": "Fruit", "root": "Root", "stem": "Stem",
        "unavailable": "Stem detection is unavailable because no Stem model has been trained.",
        "detect": "Detect Disease",
        "result": "Detection Result",
        "confidence": "Model confidence",
        "about": "About",
        "causes": "Possible causes",
        "symptoms": "Common symptoms",
        "treatment": "Treatment guidance",
        "validating": "Validating image...",
        "analysing": "Analysing image...",
        "no_root": "No root disease was detected. Try a clearer image.",
        "unknown": "The root model classified this result as unknown.",
        "healthy": "The model predicts a healthy plant part.",
        "chemical": "Chemical products and dosage vary by country and product. Use only products registered for tomato and the target disease. Follow the product label or local agricultural extension advice. No unverified dosage is provided.",
        "caution": "This is an AI prediction, not a laboratory diagnosis. Leaf and Fruit models always select one of their trained classes and are not validated to reject every unknown disease.",
        "validator_score": "Tomato validation score",
        "footer": "Academic AI Project | Tomato Disease Detection",
        "error": "An error occurred"
    },
    "اردو": {
        "subtitle": "مصنوعی ذہانت کے ذریعے ٹماٹر کی بیماریوں کا تجزیہ",
        "upload": "ٹماٹر کے پودے کی تصویر اپ لوڈ کریں",
        "camera": "یا کیمرے سے تصویر لیں",
        "validate": "تصویر کی تصدیق کریں",
        "valid": "ٹماٹر کے پودے کی تصویر قبول ہوگئی۔",
        "invalid": "غلط تصویر۔ براہِ کرم ٹماٹر کے پودے کی تصویر اپ لوڈ کریں۔",
        "part": "تصویر میں ٹماٹر کے پودے کا کون سا حصہ ہے؟",
        "leaf": "پتا", "fruit": "پھل", "root": "جڑ", "stem": "تنا",
        "unavailable": "تنے کی شناخت دستیاب نہیں کیونکہ اس کے لیے ماڈل تربیت نہیں دیا گیا۔",
        "detect": "بیماری کی شناخت کریں",
        "result": "شناخت کا نتیجہ",
        "confidence": "ماڈل کا اعتماد",
        "about": "تعارف",
        "causes": "ممکنہ وجوہات",
        "symptoms": "عام علامات",
        "treatment": "علاج سے متعلق رہنمائی",
        "validating": "تصویر کی تصدیق کی جا رہی ہے...",
        "analysing": "تصویر کا تجزیہ کیا جا رہا ہے...",
        "no_root": "جڑ کی کوئی بیماری شناخت نہیں ہوئی۔ زیادہ واضح تصویر آزمائیں۔",
        "unknown": "جڑ کے ماڈل نے اس نتیجے کو نامعلوم قرار دیا ہے۔",
        "healthy": "ماڈل کے مطابق پودے کا یہ حصہ صحت مند ہے۔",
        "chemical": "کیمیائی دوا اور اس کی مقدار ملک اور مصنوعات کے مطابق مختلف ہوتی ہے۔ صرف ٹماٹر اور متعلقہ بیماری کے لیے رجسٹرڈ دوا استعمال کریں۔ دوا کے لیبل یا مقامی زرعی ماہر کی ہدایات پر عمل کریں۔ غیر تصدیق شدہ مقدار نہیں بتائی جائے گی۔",
        "caution": "یہ مصنوعی ذہانت کی پیش گوئی ہے، لیبارٹری تشخیص نہیں۔ Leaf اور Fruit ماڈل اپنی تربیت یافتہ کلاسز میں سے ایک منتخب کرتے ہیں اور ہر نامعلوم بیماری کو مسترد کرنے کے لیے تصدیق شدہ نہیں ہیں۔",
        "validator_score": "ٹماٹر کی تصدیق کا اسکور",
        "footer": "تعلیمی مصنوعی ذہانت کا منصوبہ | ٹماٹر کی بیماریوں کی شناخت",
        "error": "خرابی پیش آگئی"
    }
}

# Disease information: English and Urdu
INFO = {
"Bacterial Spot": (
" Bacterial disease affecting leaves and sometimes fruit.",
"بیکٹیریا سے پیدا ہونے والی بیماری جو پتوں اور بعض اوقات پھلوں کو متاثر کرتی ہے۔",
"Small dark spots, sometimes surrounded by yellow areas.",
"پتوں پر چھوٹے سیاہ دھبے، بعض اوقات ان کے گرد پیلا حصہ۔",
"Use clean seedlings, avoid handling wet plants and remove badly affected material.",
"صاف پنیری استعمال کریں، گیلے پودوں کو چھونے سے گریز کریں اور شدید متاثرہ حصے ہٹا دیں۔",
"Warm, wet conditions and spread through contaminated plant material or water.",
"گرم اور مرطوب موسم، متاثرہ پودوں یا پانی کے ذریعے پھیلاؤ۔"),
"Early Blight": (
"Fungal disease commonly affecting older leaves first.",
"فنگس سے پیدا ہونے والی بیماری جو عموماً پہلے پرانے پتوں کو متاثر کرتی ہے۔",
"Brown lesions, often with concentric rings and yellowing.",
"بھورے دھبے جن میں گول حلقے بن سکتے ہیں اور پتے پیلے پڑ سکتے ہیں۔",
"Remove affected leaves, improve airflow and avoid overhead irrigation.",
"متاثرہ پتے ہٹائیں، ہوا کی آمدورفت بہتر کریں اور پتوں پر اوپر سے پانی دینے سے گریز کریں۔",
"Fungal infection favoured by warm, humid conditions.",
"فنگس کا انفیکشن، جسے گرم اور مرطوب موسم فروغ دے سکتا ہے۔"),
"Healthy": (
"No disease is indicated by the model in this image.",
"ماڈل کے مطابق تصویر میں بیماری کی کوئی علامت ظاہر نہیں ہوئی۔",
"No target disease symptoms were identified.",
"ماڈل نے متعلقہ بیماری کی علامات شناخت نہیں کیں۔",
"Continue regular monitoring, balanced irrigation and good crop hygiene.",
"پودے کی باقاعدہ نگرانی کریں، مناسب آبپاشی اور صفائی برقرار رکھیں۔",
"No disease cause indicated.",
"کسی بیماری کی وجہ ظاہر نہیں ہوئی۔"),
"Late Blight": (
"A serious disease caused by an oomycete pathogen.",
"ایک سنگین بیماری جو اومی سیٹ نامی جرثومے سے پیدا ہوتی ہے۔",
"Water-soaked lesions that can spread rapidly in humid conditions.",
"پانی جیسے گیلے دھبے جو مرطوب موسم میں تیزی سے پھیل سکتے ہیں۔",
"Remove infected material, avoid prolonged leaf wetness and seek local agricultural advice.",
"متاثرہ حصے ہٹائیں، پتوں کو دیر تک گیلا نہ رہنے دیں اور مقامی زرعی ماہر سے مشورہ کریں۔",
"Pathogen spread favoured by cool, wet conditions.",
"ٹھنڈا اور نم موسم اس بیماری کے پھیلاؤ میں مدد دے سکتا ہے۔"),
"Leaf Miner Damage": (
"Larvae feed inside leaf tissue.",
"سنڈی پتے کے اندرونی حصے میں خوراک حاصل کرتی ہے۔",
"Winding tunnels or mines visible in leaves.",
"پتوں پر ٹیڑھی میڑھی سرنگیں یا باریک لکیریں۔",
"Remove heavily damaged leaves and monitor pest activity.",
"شدید متاثرہ پتے ہٹائیں اور کیڑے کی موجودگی کی نگرانی کریں۔",
"Leaf-mining insect larvae.",
"پتے کے اندر سرنگ بنانے والے کیڑے کی سنڈیاں۔"),
"Leaf Mold": (
"Fungal disease favoured by high humidity.",
"فنگس سے پیدا ہونے والی بیماری جو زیادہ نمی میں بڑھ سکتی ہے۔",
"Yellow patches on upper leaf surfaces and mold underneath.",
"پتے کے اوپر پیلے دھبے اور نچلی سطح پر پھپھوندی۔",
"Improve ventilation and avoid prolonged leaf wetness.",
"ہوا کی آمدورفت بہتر کریں اور پتوں کو دیر تک گیلا نہ رہنے دیں۔",
"High humidity and poor air circulation.",
"زیادہ نمی اور ہوا کی کم آمدورفت۔"),
"Powdery Mildew": (
"Fungal disease affecting leaves and sometimes stems.",
"فنگس سے پیدا ہونے والی بیماری جو پتوں اور کبھی تنوں کو متاثر کرتی ہے۔",
"White powder-like patches on leaf surfaces.",
"پتوں کی سطح پر سفید پاؤڈر جیسے دھبے۔",
"Improve airflow and seek locally approved management advice.",
"ہوا کی آمدورفت بہتر کریں اور مقامی زرعی ماہر سے منظور شدہ علاج کا مشورہ لیں۔",
"Fungal infection favoured by suitable humidity and crop conditions.",
"موزوں نمی اور فصل کے حالات میں فنگس کا انفیکشن۔"),
"Septoria Leaf Spot": (
"Fungal leaf disease.",
"پتوں کی فنگس سے پیدا ہونے والی بیماری۔",
"Small circular spots with pale centres and dark margins.",
"چھوٹے گول دھبے جن کے درمیان ہلکا اور کنارے گہرے ہوتے ہیں۔",
"Remove infected lower leaves and reduce leaf wetness.",
"نچلے متاثرہ پتے ہٹائیں اور پتوں کو گیلا رکھنے سے گریز کریں۔",
"Fungal spores spread through splashing water and infected debris.",
"فنگس کے ذرات چھینٹوں اور متاثرہ باقیات کے ذریعے پھیل سکتے ہیں۔"),
"Spider Mites": (
"Tiny mites feed on plant cells.",
"ننھے مائٹس پودے کے خلیوں سے خوراک حاصل کرتے ہیں۔",
"Fine stippling, bronzing and sometimes webbing.",
"باریک نقطے، پتوں کا کانسی جیسا رنگ اور بعض اوقات جالا۔",
"Inspect leaf undersides and use integrated pest management.",
"پتوں کی نچلی سطح کا معائنہ کریں اور مربوط طریقۂ انسداد استعمال کریں۔",
"Hot, dry conditions can favour mite outbreaks.",
"گرم اور خشک موسم میں مائٹس کی تعداد بڑھ سکتی ہے۔"),
"Target Spot": (
"Fungal disease causing leaf lesions.",
"فنگس سے پیدا ہونے والی بیماری جو پتوں پر دھبے بناتی ہے۔",
"Brown circular lesions, sometimes with concentric patterns.",
"بھورے گول دھبے جن میں بعض اوقات حلقے بن جاتے ہیں۔",
"Remove affected leaves and reduce prolonged leaf wetness.",
"متاثرہ پتے ہٹائیں اور پتوں کو زیادہ دیر گیلا نہ رہنے دیں۔",
"Fungal infection and favourable moisture conditions.",
"فنگس کا انفیکشن اور نمی والے موزوں حالات۔"),
"Tomato Mosaic Virus": (
"Viral disease that can spread through contaminated hands and tools.",
"وائرس سے پیدا ہونے والی بیماری جو آلودہ ہاتھوں اور اوزاروں سے پھیل سکتی ہے۔",
"Mosaic patterns, mottling and distorted leaves.",
"پتوں پر مختلف رنگوں کے نقش، دھبے اور ٹیڑھی شکل۔",
"Remove infected plants and disinfect tools; use clean seed.",
"متاثرہ پودے ہٹائیں، اوزار صاف کریں اور صحت مند بیج استعمال کریں۔",
"Virus spread through infected plant material and contaminated tools.",
"وائرس متاثرہ پودوں اور آلودہ اوزاروں کے ذریعے پھیل سکتا ہے۔"),
"Tomato Yellow Leaf Curl Virus": (
"Viral disease commonly spread by whiteflies.",
"وائرس سے پیدا ہونے والی بیماری جو عموماً سفید مکھی سے پھیلتی ہے۔",
"Leaf curling, yellowing and stunted growth.",
"پتوں کا مڑنا، پیلا ہونا اور پودے کی بڑھوتری رک جانا۔",
"Monitor whiteflies, remove severely affected plants and use healthy seedlings.",
"سفید مکھی کی نگرانی کریں، شدید متاثرہ پودے ہٹائیں اور صحت مند پنیری استعمال کریں۔",
"Virus transmitted mainly by whiteflies.",
"یہ وائرس زیادہ تر سفید مکھی کے ذریعے منتقل ہوتا ہے۔"),
"Whitefly Damage": (
"Whiteflies feed on plant sap and may transmit viruses.",
"سفید مکھی پودے کا رس چوستی ہے اور وائرس بھی منتقل کر سکتی ہے۔",
"Small white insects under leaves, yellowing and sticky honeydew.",
"پتوں کے نیچے سفید چھوٹے کیڑے، پیلاہٹ اور چپچپا مادہ۔",
"Monitor leaf undersides and use integrated pest management.",
"پتوں کی نچلی سطح دیکھیں اور مربوط طریقۂ انسداد استعمال کریں۔",
"Whitefly infestation.",
"سفید مکھی کا حملہ۔"),
"Anthracnose": (
"Fungal disease that can affect tomato fruit.",
"فنگس سے پیدا ہونے والی بیماری جو ٹماٹر کے پھل کو متاثر کر سکتی ہے۔",
"Sunken dark lesions, especially on ripening fruit.",
"خصوصاً پکنے والے پھل پر دھنسے ہوئے سیاہ دھبے۔",
"Remove affected fruit and reduce fruit wetness.",
"متاثرہ پھل ہٹائیں اور پھل کو غیر ضروری طور پر گیلا نہ رہنے دیں۔",
"Fungal infection.",
"فنگس کا انفیکشن۔"),
"Blossom_end_rot": (
"A physiological disorder associated with irregular water supply and calcium movement.",
"ایک جسمانی مسئلہ جو بے قاعدہ آبپاشی اور کیلشیم کی ترسیل میں خرابی سے وابستہ ہے۔",
"Dark, sunken patches at the blossom end of fruit.",
"پھل کے نچلے سرے پر سیاہ اور دھنسے ہوئے دھبے۔",
"Maintain consistent soil moisture and assess soil nutrients.",
"مٹی میں نمی یکساں رکھیں اور غذائی اجزا کا جائزہ لیں۔",
"Water stress and calcium transport problems.",
"پانی کی کمی بیشی اور کیلشیم کی ترسیل میں مسئلہ۔"),
"Cracking": (
"Fruit cracking often follows sudden changes in water availability.",
"پھل کا پھٹنا عموماً پانی کی مقدار میں اچانک تبدیلی کے بعد ہوتا ہے۔",
"Splits or cracks on fruit surface.",
"پھل کی سطح پر دراڑیں یا شگاف۔",
"Maintain even irrigation and harvest ripe fruit promptly.",
"آبپاشی یکساں رکھیں اور پکے ہوئے پھل بروقت توڑیں۔",
"Rapid fruit growth and changing water supply.",
"پھل کی تیز بڑھوتری اور پانی کی مقدار میں تبدیلی۔"),
"Early_Blight": (
"Fungal disease that may affect fruit and other plant parts.",
"فنگس سے پیدا ہونے والی بیماری جو پھل اور پودے کے دوسرے حصوں کو متاثر کر سکتی ہے۔",
"Dark lesions and decay.",
"گہرے دھبے اور گلنے سڑنے کی علامات۔",
"Remove affected material and seek local agricultural guidance.",
"متاثرہ حصہ ہٹائیں اور مقامی زرعی ماہر سے رہنمائی لیں۔",
"Fungal infection.",
"فنگس کا انفیکشن۔"),
"Fruitworm": (
"Insect larvae can feed on tomato fruit.",
"کیڑے کی سنڈیاں ٹماٹر کے پھل کو نقصان پہنچا سکتی ہیں۔",
"Entry holes, frass and damaged fruit tissue.",
"پھل میں سوراخ، کیڑے کا فضلہ اور اندرونی نقصان۔",
"Monitor plants and use locally approved integrated pest management.",
"پودوں کی نگرانی کریں اور مقامی طور پر منظور شدہ مربوط طریقۂ انسداد استعمال کریں۔",
"Fruit-feeding insect larvae.",
"پھل کو نقصان پہنچانے والے کیڑے کی سنڈیاں۔"),
"Late_Blight": (
"A serious oomycete disease.",
"اومی سیٹ سے پیدا ہونے والی سنگین بیماری۔",
"Water-soaked lesions and fruit decay.",
"پانی جیسے دھبے اور پھل کا گلنا۔",
"Remove infected material and seek local disease-management advice.",
"متاثرہ حصے ہٹائیں اور مقامی زرعی ماہر سے مشورہ کریں۔",
"Pathogen infection favoured by wet conditions.",
"نم حالات میں بیماری پیدا کرنے والے جرثومے کا پھیلاؤ۔"),
"Mold": (
"A general mold category; exact cause requires confirmation.",
"پھپھوندی کی عمومی قسم؛ اصل وجہ کی تصدیق ضروری ہے۔",
"Visible mold-like growth or fruit decay.",
"پھپھوندی جیسی تہہ یا پھل کا گلنا۔",
"Remove decayed fruit and improve ventilation and sanitation.",
"سڑا ہوا پھل ہٹائیں اور ہوا کی آمدورفت و صفائی بہتر بنائیں۔",
"Possible fungal or storage-related decay.",
"ممکنہ فنگس یا ذخیرہ کرنے سے متعلق خرابی۔"),
"fusarium_crown_rot": (
"Soil-associated fungal disease affecting the crown.",
"مٹی سے وابستہ فنگس جو پودے کے نچلے حصے کو متاثر کرتی ہے۔",
"Crown lesions, wilting or plant decline.",
"نچلے تنے پر دھبے، مرجھانا یا پودے کی کمزوری۔",
"Remove severely affected plants and seek local soil-management advice.",
"شدید متاثرہ پودے ہٹائیں اور مٹی کے انتظام کے لیے مقامی ماہر سے مشورہ کریں۔",
"Soil-borne Fusarium fungus.",
"مٹی میں موجود فیوزیریم فنگس۔"),
"fusarium_wilt": (
"Soil-borne fungal disease affecting water movement.",
"مٹی میں موجود فنگس جو پودے میں پانی کی ترسیل متاثر کرتی ہے۔",
"Yellowing and wilting.",
"پتے پیلے پڑنا اور پودے کا مرجھانا۔",
"Use resistant varieties where available and avoid moving contaminated soil.",
"مزاحم اقسام استعمال کریں اور آلودہ مٹی منتقل نہ کریں۔",
"Soil-borne Fusarium infection.",
"مٹی میں موجود فیوزیریم فنگس کا انفیکشن۔"),
"healthy_root": (
"The model detected the healthy-root category.",
"ماڈل نے جڑ کو صحت مند قرار دیا ہے۔",
"No target root disease was detected.",
"ماڈل نے متعلقہ جڑ کی بیماری شناخت نہیں کی۔",
"Maintain well-drained soil and good crop management.",
"مٹی میں نکاسیٔ آب بہتر رکھیں اور فصل کی مناسب دیکھ بھال کریں۔",
"No target root disease indicated.",
"جڑ کی متعلقہ بیماری ظاہر نہیں ہوئی۔"),
"phytophthora_rot": (
"Water-mould disease favoured by wet soil.",
"پانی میں پھلنے والے جرثومے سے پیدا ہونے والی بیماری جو گیلی مٹی میں بڑھتی ہے۔",
"Root decay, discolouration and wilting.",
"جڑوں کا گلنا، رنگ بدلنا اور پودے کا مرجھانا۔",
"Improve drainage and avoid waterlogging.",
"نکاسیٔ آب بہتر بنائیں اور پانی کھڑا نہ ہونے دیں۔",
"Wet soil and Phytophthora infection.",
"گیلی مٹی اور فائٹوفتھورا کا انفیکشن۔"),
"pythium_root_rot": (
"Soil-borne disease often associated with excessive moisture.",
"مٹی سے وابستہ بیماری جو اکثر ضرورت سے زیادہ نمی میں بڑھتی ہے۔",
"Soft, discoloured or decaying roots.",
"نرم، رنگ بدلی ہوئی یا گلتی ہوئی جڑیں۔",
"Improve drainage and use clean growing media.",
"نکاسیٔ آب بہتر بنائیں اور صاف اگاؤ والی مٹی استعمال کریں۔",
"Pythium infection and excessive moisture.",
"پائتھیم کا انفیکشن اور ضرورت سے زیادہ نمی۔"),
"rhizoctonia_rot": (
"Fungal disease affecting roots and lower stems.",
"فنگس سے پیدا ہونے والی بیماری جو جڑوں اور نچلے تنے کو متاثر کرتی ہے۔",
"Brown lesions and damaged root tissue.",
"بھورے دھبے اور جڑوں کے ٹشو کو نقصان۔",
"Use clean planting media and avoid excessive moisture.",
"صاف مٹی استعمال کریں اور ضرورت سے زیادہ نمی سے بچیں۔",
"Rhizoctonia fungus in soil.",
"مٹی میں موجود رائزوکٹونیا فنگس۔"),
"root_knot_nematode": (
"Microscopic nematodes cause swellings on roots.",
"خوردبینی نیماٹوڈ جڑوں پر گانٹھیں پیدا کرتے ہیں۔",
"Root galls and poor plant growth.",
"جڑوں پر گانٹھیں اور پودے کی کمزور بڑھوتری۔",
"Use clean seedlings and seek local nematode management advice.",
"صاف پنیری استعمال کریں اور نیماٹوڈ کے انتظام کے لیے زرعی ماہر سے مشورہ کریں۔",
"Root-knot nematode infestation.",
"روٹ ناٹ نیماٹوڈ کا حملہ۔"),
"unknown": (
"The root model could not match the condition to a named disease class.",
"جڑ کا ماڈل اس کیفیت کو کسی مخصوص بیماری کی کلاس سے نہیں ملا سکا۔",
"The cause cannot be determined from this prediction alone.",
"صرف اس پیش گوئی سے اصل وجہ معلوم نہیں کی جا سکتی۔",
"Seek confirmation from an agricultural specialist.",
"زرعی ماہر سے تصدیق کروائیں۔",
"Cause not established.",
"وجہ کی تصدیق نہیں ہوئی۔"),
"verticillium_wilt": (
"Soil-borne fungal disease causing vascular wilting.",
"مٹی سے پیدا ہونے والی فنگس جو پودے کی نالیوں کو متاثر کر سکتی ہے۔",
"Yellowing and wilting, often starting on older leaves.",
"پیلے پتے اور مرجھانا، اکثر پرانے پتوں سے آغاز۔",
"Use resistant varieties where available and avoid moving contaminated soil.",
"مزاحم اقسام استعمال کریں اور آلودہ مٹی منتقل نہ کریں۔",
"Verticillium fungus in soil.",
"مٹی میں موجود ورٹیسیلیم فنگس۔")
}

DISPLAY_NAMES = {
"Blossom_end_rot": ("Blossom-end rot", "پھول والے سرے کا سڑاؤ"),
"Early_Blight": ("Early Blight", "ابتدائی جھلساؤ"),
"Late_Blight": ("Late Blight", "پچھیتی جھلساؤ"),
"fusarium_crown_rot": ("Fusarium Crown Rot", "فیوزیریم سے نچلے تنے کا سڑاؤ"),
"fusarium_wilt": ("Fusarium Wilt", "فیوزیریم سے مرجھاؤ"),
"healthy_root": ("Healthy Root", "صحت مند جڑ"),
"phytophthora_rot": ("Phytophthora Root Rot", "فائٹوفتھورا سے جڑوں کا سڑاؤ"),
"pythium_root_rot": ("Pythium Root Rot", "پائتھیم سے جڑوں کا سڑاؤ"),
"rhizoctonia_rot": ("Rhizoctonia Root Rot", "رائزوکٹونیا سے جڑوں کا سڑاؤ"),
"root_knot_nematode": ("Root-knot Nematode", "جڑوں میں گانٹھ پیدا کرنے والا نیماٹوڈ"),
"verticillium_wilt": ("Verticillium Wilt", "ورٹیسیلیم سے مرجھاؤ"),
"Tomato Yellow Leaf Curl Virus": ("Tomato Yellow Leaf Curl Virus", "ٹماٹر کے پتوں کے مڑنے کا وائرس"),
"Tomato Mosaic Virus": ("Tomato Mosaic Virus", "ٹماٹر موزیک وائرس"),
"Septoria Leaf Spot": ("Septoria Leaf Spot", "سیپٹوریا پتوں کے دھبے"),
"Leaf Miner Damage": ("Leaf Miner Damage", "پتوں میں سرنگ بنانے والے کیڑے کا نقصان"),
"Whitefly Damage": ("Whitefly Damage", "سفید مکھی کا نقصان"),
"Spider Mites": ("Spider Mite Damage", "مائٹس کا نقصان")
}

def display_name(name, language):
    en, ur = DISPLAY_NAMES.get(name, (name.replace("_", " "), name.replace("_", " ")))
    return en if language == "English" else ur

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
    root = YOLO(os.path.join(MODEL_DIR, "root_best.pt"))
    return validator, leaf, fruit, root

def prepare_image(image):
    return np.asarray(
        image.convert("RGB").resize((224, 224)),
        dtype=np.float32
    )

def validate_tomato(image, validator):
    arr = prepare_image(image)
    arr = preprocess_input(arr.copy())
    arr = np.expand_dims(arr, axis=0)
    score = float(validator.predict(arr, verbose=0)[0][0])
    return score, score >= 0.10

def classify_image(image, model, classes, use_preprocessing):
    arr = prepare_image(image)
    if use_preprocessing:
        arr = preprocess_input(arr.copy())
    arr = np.expand_dims(arr, axis=0)
    prediction = model.predict(arr, verbose=0)[0]
    index = int(np.argmax(prediction))
    return classes[index], float(prediction[index])

def clear_results():
    for key in [
        "validation_done", "validation_score", "prediction",
        "confidence", "prediction_part", "root_image"
    ]:
        st.session_state.pop(key, None)

st.title("🍅 Tomato Disease Detection")
language = st.selectbox("Language / زبان", ["English", "اردو"])
t = TEXT[language]

st.write(t["subtitle"])
st.divider()

st.subheader(t["upload"])
uploaded = st.file_uploader(
    t["upload"], type=["jpg", "jpeg", "png"], key="uploaded_image"
)
camera = st.camera_input(t["camera"], key="camera_image")

image_file = camera if camera is not None else uploaded

if image_file is not None:
    image_bytes = image_file.getvalue()
    image_hash = hashlib.sha256(image_bytes).hexdigest()

    if st.session_state.get("current_image_hash") != image_hash:
        clear_results()
        st.session_state["current_image_hash"] = image_hash

    try:
        image = Image.open(image_file).convert("RGB")
    except Exception:
        st.error(t["invalid"])
        st.stop()

    st.image(image, caption=t["upload"], use_container_width=True)

    if st.button(t["validate"], type="primary"):
        clear_results()
        with st.spinner(t["validating"]):
            try:
                validator, _, _, _ = load_models()
                score, valid = validate_tomato(image, validator)
                st.session_state["validation_done"] = valid
                st.session_state["validation_score"] = score
            except Exception as e:
                st.error(f"{t['error']}: {e}")
                st.stop()

    if st.session_state.get("validation_done") is True:
        st.success(t["valid"])
        st.caption(
            f"{t['validator_score']}: "
            f"{st.session_state['validation_score']:.2%}"
        )

        st.subheader(t["part"])
        labels = {
            t["leaf"]: "Leaf",
            t["fruit"]: "Fruit",
            t["root"]: "Root",
            t["stem"]: "Stem"
        }
        selected_label = st.radio(
            t["part"], list(labels.keys()), horizontal=True
        )
        selected_part = labels[selected_label]

        if selected_part == "Stem":
            st.warning(t["unavailable"])
            clear_prediction = True
            st.session_state.pop("prediction", None)
            st.session_state.pop("prediction_part", None)
        elif st.button(t["detect"], type="primary"):
            with st.spinner(t["analysing"]):
                try:
                    _, leaf_model, fruit_model, root_model = load_models()
                    name = None
                    confidence = None
                    root_image = None

                    if selected_part == "Leaf":
                        name, confidence = classify_image(
                            image, leaf_model, LEAF_CLASSES, True
                        )
                    elif selected_part == "Fruit":
                        name, confidence = classify_image(
                            image, fruit_model, FRUIT_CLASSES, False
                        )
                    elif selected_part == "Root":
                        result = root_model.predict(
                            source=image, imgsz=512, verbose=False
                        )[0]

                        if result.boxes is not None and len(result.boxes) > 0:
                            best_index = int(
                                result.boxes.conf.cpu().numpy().argmax()
                            )
                            class_id = int(
                                result.boxes.cls[best_index].item()
                            )
                            confidence = float(
                                result.boxes.conf[best_index].item()
                            )
                            name = ROOT_CLASSES.get(class_id, "unknown")
                            root_image = result.plot()

                    st.session_state["prediction"] = name
                    st.session_state["confidence"] = confidence
                    st.session_state["prediction_part"] = selected_part
                    st.session_state["root_image"] = root_image

                except Exception as e:
                    st.error(f"{t['error']}: {e}")

    elif st.session_state.get("validation_done") is False:
        st.error(t["invalid"])

if (
    st.session_state.get("prediction_part")
    and st.session_state.get("prediction_part") != "Stem"
):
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
        st.markdown(f"### {display_name(name, language)}")

        if confidence is not None:
            st.metric(t["confidence"], f"{confidence:.2%}")

        if name in ("unknown",):
            st.warning(t["unknown"])
        elif name in ("Healthy", "healthy_root"):
            st.success(t["healthy"])

        if name in INFO:
            data = INFO[name]
            if language == "English":
                about, symptoms, treatment, causes = (
                    data[0], data[2], data[4], data[6]
                )
            else:
                about, symptoms, treatment, causes = (
                    data[1], data[3], data[5], data[7]
                )
        else:
            if language == "English":
                about = "Disease-specific information is not available."
                causes = "The exact cause cannot be confirmed from this prediction."
                symptoms = "Consult an agricultural specialist for confirmation."
                treatment = "Use clean cultivation practices and seek local advice."
            else:
                about = "اس بیماری کی مخصوص معلومات دستیاب نہیں۔"
                causes = "صرف اس پیش گوئی سے اصل وجہ کی تصدیق نہیں ہو سکتی۔"
                symptoms = "تصدیق کے لیے زرعی ماہر سے مشورہ کریں۔"
                treatment = "فصل کی صفائی کا خیال رکھیں اور مقامی زرعی ماہر سے مشورہ کریں۔"

        st.markdown(f"**{t['about']}**")
        st.write(about)

        st.markdown(f"**{t['causes']}**")
        st.write(causes)

        st.markdown(f"**{t['symptoms']}**")
        st.write(symptoms)

        st.markdown(f"**{t['treatment']}**")
        st.write(treatment)

        st.info(t["chemical"])
        st.warning(t["caution"])

st.divider()
st.caption(t["footer"])
