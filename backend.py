import os
import re
import math
import uuid
import warnings
import datetime as dt
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "animal_condition_merged.csv")
RISK_CUTOFF = 0.30
VERSION = "VetCare-Jeddah v2.2 (RF Classifier + Profile + Feedback)"

# ---------- 1) Load & Clean CSV Dataset (No SQL) ----------
raw = pd.read_csv(PATH)
raw.columns = raw.columns.str.strip().str.lower()
if "source" not in raw.columns:
    raw["source"] = "original"

sc = [f"symptoms{i}" for i in range(1, 6)]
EMPTY = {"", "none", "nan", "n/a", "na", "-", "null", "no symptom", "no symptoms"}
norm = lambda x: " ".join(str(x).strip().lower().replace("_", " ").replace("-", " ").split())

SYN = {
    "severe swellimg": "severe swelling", "high moratality": "high mortality", "pains": "pain",
    "anorexia": "loss of appetite", "labored breathing": "breathing difficulty",
    "heavy breathing": "breathing difficulty", "difficulty in breathing": "breathing difficulty",
    "diffculty breathing": "breathing difficulty", "difficultty in breathing": "breathing difficulty",
    "difficulty breathing": "breathing difficulty", "abdminal pain": "abdominal pain",
    "abdonormal pain": "abdominal pain", "abdonormal discomfort": "abdominal discomfort",
    "anaemia": "anemia", "aneamia": "anemia", "abnormalalities": "abnormalities",
    "anversion to light": "aversion to light", "blood on faces": "blood in stool",
    "blood in faces": "blood in stool", "blood stool": "blood in stool",
    "bloody diarhhea": "bloody diarrhea", "despression": "depression", "diarrhoea": "diarrhea",
    "difficulty in swallowing": "difficulty swallowing", "diffulty swallowing": "difficulty swallowing",
    "difficult in walking": "difficulty walking", "difficulty in walking": "difficulty walking",
    "difficulty in walk": "difficulty walking", "difficulty breating": "breathing difficulty",
    "tachypea": "tachypnea", "decrease appetite": "loss of appetite",
    "decreased appetite": "loss of appetite", "lack of appetite": "loss of appetite",
    "loss of appettite": "loss of appetite", "loss od appetite": "loss of appetite",
    "inappetence": "loss of appetite", "inappentence": "loss of appetite",
    "discharge from eye": "eye discharge", "discharge from eyes": "eye discharge",
    "eye disharge": "eye discharge", "eye discharges": "eye discharge",
    "occular discharge": "ocular discharge", "dizzines": "dizziness", "dull ness": "dullness",
    "facial swelling,": "facial swelling", "excession salivation": "excessive salivation",
    "excess salivation": "excessive salivation", "salivating": "excessive salivation",
    "salivation": "excessive salivation", "fluffed feather": "ruffled feathers",
    "fluffed feathers": "ruffled feathers", "grinding of teeth": "grinding teeth",
    "head ache": "headache", "high body temperaure": "high body temperature",
    "hyperaestesia": "hyperesthesia", "join pains": "joint pain", "lesions": "lesion",
    "muscles ache": "muscle pain", "muscle aches": "muscle pain", "nause": "nausea",
    "nosebleeds": "nosebleed", "nose bleeds": "nosebleed", "oedema": "edema",
    "pnemonia": "pneumonia", "shaking oh head": "shaking head", "scartches": "scratching",
    "scartch": "scratching", "scratches": "scratching", "scartching": "scratching",
    "shortness of breath.": "shortness of breath", "skin colour change": "skin color change",
    "skin reashes": "skin rashes", "sweat": "sweats", "tremor": "tremors", "ulcers": "ulcer",
    "vomitting": "vomiting", "watery eyes": "watery eye", "week pulse": "weak pulse",
    "weightloss": "weight loss", "swolling of joint": "swelling of joints",
    "swelling on joints": "swelling of joints", "lathargy": "lethargy", "weekness": "weakness",
    "seizuers": "seizures", "legness": "lameness", "fatique": "fatigue",
    "listless": "listlessness", "rapid heartbeats": "rapid heart rate",
    "tear produce": "tear production", "itches": "itching", "itchiness": "itching",
    "bleeding wounds": "bleeding from wounds", "bloody urine": "blood in urine",
    "drop in milk production": "decrease in milk production", "changed gait": "change in gait",
    "thivk skin": "thick skin",
}

df = raw.dropna(subset=["dangerous"]).copy()
for c in ["animalname", "dangerous"] + sc:
    df[c] = df[c].map(norm)
df["emergency"] = (df["dangerous"] == "yes").astype(int)
df["symptoms"] = df.apply(lambda r: tuple(sorted({SYN.get(r[c], r[c]) for c in sc} - EMPTY)), axis=1)
df["group"] = df["symptoms"].map("|".join)
df["is_added"] = (df["source"].astype(str).str.lower() == "added").astype(int)
df = (df.sort_values(["emergency", "is_added"], ascending=[False, True])
        .drop_duplicates("group").reset_index(drop=True))
real = df[df.is_added == 0].reset_index(drop=True)
added = df[df.is_added == 1].reset_index(drop=True)

# ---------- 2) Feature Encoding & Random Forest Model ----------
ALL = {s for t in df["symptoms"] for s in t}
cnt = Counter(s for t in real["symptoms"] for s in t)
keep = sorted(s for s, c in cnt.items() if c >= 3)
mlb = MultiLabelBinarizer(classes=keep).fit([keep])
encode = lambda sets: pd.DataFrame(mlb.transform([tuple(s for s in t if s in keep) for t in sets]), columns=keep)

X_real, X_added = encode(real["symptoms"]), encode(added["symptoms"])
y_real, y_added = real["emergency"].values, added["emergency"].values
model = RandomForestClassifier(
    300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=0, n_jobs=-1
).fit(pd.concat([X_real, X_added], ignore_index=True), np.r_[y_real, y_added])

FEAT_IMP = dict(zip(keep, model.feature_importances_))

FIX = {
    "dogs": "dog", "goats": "goat", "pigs": "pig", "mules": "mule", "moos": "moose",
    "cattle": "cow", "buffaloes": "buffalo", "hyaenas": "hyena", "wolves": "wolf",
    "birds": "bird", "other birds": "bird", "black tailed deer": "deer",
    "white tailed deer": "deer", "mule deer": "deer", "sika deer": "deer",
}
SPECIES = sorted({FIX.get(a, a) for a in real["animalname"]})

# ---------- 3) Clinical Safety Rules ----------
RED_PATTERNS = [
    "seizure", "convuls", "bleed", "blood", "paraly", "breathing difficulty",
    "dyspnea", "death", "stumbling", "epistaxis", "abortion",
]
TEMP_RANGE_F = {
    "dog": (101.0, 102.5), "cat": (100.5, 102.5), "cow": (100.4, 102.8), "buffalo": (100.4, 102.8),
    "sheep": (100.9, 103.8), "goat": (101.5, 103.5), "horse": (99.0, 101.5), "pig": (101.8, 103.6),
    "rabbit": (101.0, 103.0), "chicken": (105.0, 107.0),
}

def safety_check(species, symptoms, temp=None):
    why = [f"Urgent clinical sign: {s}" for s in symptoms if any(p in s for p in RED_PATTERNS)]
    r = TEMP_RANGE_F.get(species)
    if temp is not None and r:
        if temp >= r[1] + 1.5:
            why.append(f"High fever {temp}°F (normal {r[0]}–{r[1]}°F for {species})")
        if temp <= r[0] - 2.0:
            why.append(f"Hypothermia {temp}°F (normal {r[0]}–{r[1]}°F for {species})")
    return list(dict.fromkeys(why))

def risk_assessment(symptoms):
    known = [s for s in symptoms if s in ALL]
    usable = [s for s in known if s in keep]
    if not known or not usable:
        return {"label": "Unavailable", "p": None, "used": usable, "drivers": []}
    p = float(model.predict_proba(encode([tuple(usable)]))[0, 1])
    drivers = sorted(usable, key=lambda s: FEAT_IMP.get(s, 0.0), reverse=True)
    return {
        "label": "Dangerous" if p >= RISK_CUTOFF else "Not dangerous",
        "p": p,
        "used": usable,
        "drivers": drivers,
    }

# ---------- 4) First-Aid Knowledge Base ----------
KB = [
    ("Seizures / Convulsions", "Keep the animal away from sharp objects and never put anything in its mouth. Keep it quiet, warm, and transport to a vet immediately.", "seizure fits convulsions shaking collapse"),
    ("Breathing Difficulty", "Keep the animal calm, cool, and stress-free. Do not force food or water, and head to an emergency vet immediately.", "breathing difficulty gasping panting dyspnea cough"),
    ("Active Bleeding", "Apply firm, gentle pressure using a clean cloth. If soaked, layer another cloth on top without removing the first. Seek immediate vet care.", "bleeding blood wound nosebleed"),
    ("Vomiting & Diarrhea", "Offer small sips of water. Dehydration escalates rapidly in small or young animals—contact a vet if persistent or bloody.", "vomiting diarrhea loose stool dehydration"),
    ("Fever / Elevated Temperature", "Move the animal to a cool, shaded area with fresh water. Never give human medications. Have a vet evaluate persistent fever.", "fever high temperature hot weakness"),
    ("Skin or Eye Irritation", "Prevent scratching or rubbing, keep the area clean, and monitor closely. Schedule a veterinary visit if signs persist.", "itching scratching skin rashes eye discharge watery eye hair loss lesion"),
    ("Suspected Bloat", "A hard, swollen abdomen with restlessness is life-threatening. Transport to an emergency clinic immediately.", "bloat swollen belly distended abdomen"),
]
_tf = TfidfVectorizer().fit([k[2] + " " + k[0] for k in KB])
_kb = _tf.transform([k[2] + " " + k[0] for k in KB])
KB_MIN_SIM = 0.15

def retrieve_guidance(symptoms):
    if not symptoms:
        return None
    q = _tf.transform([" ".join(symptoms)])
    s = cosine_similarity(q, _kb)[0]
    i = int(s.argmax())
    if s[i] < KB_MIN_SIM:
        return None
    return {"topic": KB[i][0], "text": KB[i][1], "score": round(float(s[i]), 2)}

# ---------- 5) Jeddah Clinics, Districts & Ambulance Fleet ----------
JEDDAH_CLINICS = [
    {
        "name": "European Veterinary Clinic",
        "district": "Al Aziziyah / Central Jeddah",
        "address": "P.O Box 15454, Jeddah 21444",
        "lat": 21.5424,
        "lon": 39.1980,
        "caps": {"small", "exotic"},
        "emergency_24h": True,
        "phone": "+966 12 667 6330 / Emergency: +966 50 653 0565",
        "services": "Emergency 24/7, Surgery, Small Pets Specialist, Diagnostics",
        "rating": 4.9,
    },
    {
        "name": "Happy Pet Veterinary Clinic",
        "district": "Al Zahra'a / Sultan St",
        "address": "Al-Ameer Sultan SABA Center, Al-Zahra'a, Jeddah 23522",
        "lat": 21.5810,
        "lon": 39.1653,
        "caps": {"small"},
        "emergency_24h": False,
        "phone": "+966 12 616 4030",
        "services": "Surgery, Vaccination, Dental, General Care",
        "rating": 4.8,
    },
    {
        "name": "Al Hamra Pet Care Clinic",
        "district": "Al Hamra / Corniche",
        "address": "Al Hamra District, Jeddah",
        "lat": 21.5520,
        "lon": 39.1820,
        "caps": {"small"},
        "emergency_24h": False,
        "phone": "+966 12 663 5289 / +966 54 547 7883",
        "services": "Surgery, Vaccination, General Practice",
        "rating": 4.7,
    },
    {
        "name": "Royal Pet Clinic",
        "district": "Al Mohammadiyah",
        "address": "Safia Bint Abdulmutalib St, Al Mohammadiyah, Jeddah",
        "lat": 21.5169,
        "lon": 39.1784,
        "caps": {"small", "exotic"},
        "emergency_24h": False,
        "phone": "+966 50 477 0990",
        "services": "Small Animal Clinic, Surgery, Dental, Vaccination",
        "rating": 4.8,
    },
    {
        "name": "My Pet Clinic",
        "district": "Sari St / Al Salamah",
        "address": "Sari Street, Jeddah",
        "lat": 21.5291,
        "lon": 39.1947,
        "caps": {"small", "exotic"},
        "emergency_24h": True,
        "phone": "+966 53 057 5752",
        "services": "Emergency Care, Surgery, Specialized Team",
        "rating": 4.6,
    },
]

JEDDAH_DISTRICTS = {
    "Al Marwah (North Jeddah)": (21.6185, 39.2055),
    "Al Zahra'a / Sultan St": (21.5810, 39.1653),
    "Al Mohammadiyah": (21.5169, 39.1784),
    "Al Hamra / Corniche": (21.5520, 39.1820),
    "Sari St / Al Salamah": (21.5291, 39.1947),
    "Al Rawdah / Tahlia St": (21.5580, 39.1720),
    "Obhur / North Corniche": (21.7120, 39.1240),
    "Al Aziziyah / Central Jeddah": (21.5424, 39.1980),
    "Al Naseem / East Jeddah": (21.5150, 39.2350),
    "Al Jamea / South Jeddah": (21.4880, 39.2450),
}
AREAS = list(JEDDAH_DISTRICTS.keys())

JEDDAH_UNITS = [
    {"unit_id": "JED-AMB-01", "driver": "Capt. Tariq Al-Ghamdi",



