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
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

warnings.filterwarnings("ignore")

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "animal_condition_merged.csv")
RISK_CUTOFF = 0.30
VERSION = "prototype-3.0 (CSV ML + Jeddah GPS + Stray & Dispatch)"

# ---------- 1) Load + clean CSV dataset (No SQL database) ----------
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

# ---------- 2) Features + Random Forest ----------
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

FIX = {
    "dogs": "dog", "goats": "goat", "pigs": "pig", "mules": "mule", "moos": "moose",
    "cattle": "cow", "buffaloes": "buffalo", "hyaenas": "hyena", "wolves": "wolf",
    "birds": "bird", "other birds": "bird", "black tailed deer": "deer",
    "white tailed deer": "deer", "mule deer": "deer", "sika deer": "deer",
}
SPECIES = sorted({FIX.get(a, a) for a in real["animalname"]})

# ---------- 3) Safety rules ----------
RED_PATTERNS = [
    "seizure", "convuls", "bleed", "blood", "paraly", "breathing difficulty",
    "dyspnea", "death", "stumbling", "epistaxis", "abortion",
]
URGENT_TEXT = [
    r"collaps", r"unconscious", r"not breathing", r"(can'?t|cannot|unable to) breathe",
    r"struggling to breathe", r"gasping", r"(can'?t|cannot|unable to) stand", r"poison",
    r"hit by (a )?car", r"chok(e|ing)", r"\bfits?\b", r"seizure", r"convuls",
    r"won'?t stop bleeding", r"heavy bleeding", r"bleeding a lot", r"trapped", r"stuck",
]
TEMP_RANGE_F = {
    "dog": (101.0, 102.5), "cat": (100.5, 102.5), "cow": (100.4, 102.8), "buffalo": (100.4, 102.8),
    "sheep": (100.9, 103.8), "goat": (101.5, 103.5), "horse": (99.0, 101.5), "pig": (101.8, 103.6),
    "rabbit": (101.0, 103.0), "chicken": (105.0, 107.0),
}

def safety_check(species, symptoms, text="", temp=None):
    why = []
    why += [f"urgent sign: {s}" for s in symptoms if any(p in s for p in RED_PATTERNS)]
    t = (text or "").lower().replace("\u2019", "'")
    why += [f"urgent wording in the report: '{m.group(0)}'" for p in URGENT_TEXT for m in [re.search(p, t)] if m]
    r = TEMP_RANGE_F.get(species)
    if temp is not None and r:
        if temp >= r[1] + 1.5:
            why.append(f"high temperature {temp}F (normal {r[0]}-{r[1]}F for {species})")
        if temp <= r[0] - 2.0:
            why.append(f"low temperature {temp}F (normal {r[0]}-{r[1]}F for {species})")
    return list(dict.fromkeys(why))

def risk_assessment(symptoms):
    known = [s for s in symptoms if s in ALL]
    usable = [s for s in known if s in keep]
    if not known or not usable:
        return {"label": "Unavailable", "p": None, "used": usable}
    p = float(model.predict_proba(encode([tuple(usable)]))[0, 1])
    return {"label": "Dangerous" if p >= RISK_CUTOFF else "Not dangerous", "p": p, "used": usable}

# ---------- A) Local symptom extractor ----------
OWNER_WORDS = {
    "throwing up": "vomiting", "threw up": "vomiting", "puking": "vomiting", "vomit": "vomiting",
    "runny stool": "diarrhea", "loose stool": "diarrhea", "diarrhoea": "diarrhea",
    "not eating": "loss of appetite", "won't eat": "loss of appetite", "off food": "loss of appetite",
    "no appetite": "loss of appetite", "can't breathe": "breathing difficulty",
    "cannot breathe": "breathing difficulty", "hard to breathe": "breathing difficulty",
    "struggling to breathe": "breathing difficulty", "panting heavily": "breathing difficulty",
    "gasping": "breathing difficulty", "fits": "seizures", "fitting": "seizures",
    "convulsing": "seizures", "bleeding": "bleeding", "blood": "bleeding",
    "scratching a lot": "scratching", "itchy": "itching", "tired": "tiredness",
    "lethargic": "tiredness", "weak": "weakness", "limp": "limping", "lame": "limping",
    "high temperature": "fever", "hot": "fever", "coughing": "cough",
    "swollen belly": "bloat", "bloated": "bloat", "shaking head": "shaking head", "sneezing": "sneezing",
}

def extract_symptoms(text):
    t = " " + (text or "").lower().replace("_", " ") + " "
    found = {SYN.get(s, s) for s in ALL if re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", t)}
    found |= {SYN.get(v, v) for k, v in OWNER_WORDS.items() if k in t}
    return sorted(s for s in found if s in ALL)

def follow_up_questions(species, symptoms, text, temp):
    q = []
    if not any(p in s for s in symptoms for p in ["breath", "dyspnea"]):
        q.append("Is the animal breathing normally (no gasping, no open-mouth breathing)?")
    if not any("bleed" in s or "blood" in s for s in symptoms):
        q.append("Is there any bleeding or blood in stool, urine or vomit?")
    if not any("seiz" in s or "convuls" in s for s in symptoms):
        q.append("Has the animal had a fit, collapse or loss of consciousness?")
    if temp is None:
        q.append("Can you take the temperature? (Enter it in °F)")
    q.append("Since when are the signs present, and are they getting worse?")
    return q[:4]

# ---------- B) First-aid knowledge base ----------
KB = [
    ("Seizures / convulsions", "Keep the animal away from hazards and do not put anything in its mouth. Keep it quiet and warm and go to a vet immediately.", "seizure fits convulsions shaking collapse"),
    ("Breathing difficulty", "Keep the animal calm, avoid stress and heat, and get to a vet immediately. Do not force food or water.", "breathing difficulty gasping panting dyspnea cough"),
    ("Bleeding", "Apply gentle direct pressure with a clean cloth. Do not remove soaked cloth, add more on top. Go to a vet.", "bleeding blood wound nosebleed"),
    ("Vomiting and diarrhea", "Offer small amounts of water. Dehydration can develop quickly in young or small animals - contact a vet if it continues or there is blood.", "vomiting diarrhea loose stool dehydration"),
    ("Fever", "Provide shade and water. Do not give human medicine. A vet should check a persistent or high fever.", "fever high temperature hot weakness"),
    ("Mild skin or eye irritation", "Prevent scratching, keep the area clean and watch for change. Book a routine vet visit if it continues.", "itching scratching skin rashes eye discharge watery eye hair loss lesion"),
    ("Bloat", "A swollen hard belly with discomfort can be life-threatening in many species. Go to a vet immediately.", "bloat swollen belly distended abdomen"),
]
_tf = TfidfVectorizer().fit([k[2] + " " + k[0] for k in KB])
_kb = _tf.transform([k[2] + " " + k[0] for k in KB])
KB_MIN_SIM = 0.15

def retrieve_guidance(symptoms, text):
    q = _tf.transform([" ".join(symptoms) + " " + (text or "")])
    s = cosine_similarity(q, _kb)[0]
    i = int(s.argmax())
    if s[i] < KB_MIN_SIM:
        return None
    return {"topic": KB[i][0], "text": KB[i][1], "score": round(float(s[i]), 2)}

# ---------- C) Jeddah Real Clinics, Districts & Rescue Units ----------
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
    {"unit_id": "JED-AMB-01", "driver": "Capt. Tariq Al-Ghamdi", "phone": "+966 50 112 3401", "base": "North Jeddah (Al Marwah)", "lat": 21.6150, "lon": 39.2010},
    {"unit_id": "JED-AMB-02", "driver": "Capt. Faisal Al-Harbi", "phone": "+966 50 112 3402", "base": "Central Jeddah (Al Aziziyah)", "lat": 21.5424, "lon": 39.1980},
    {"unit_id": "JED-AMB-03", "driver": "Capt. Omar Al-Zahrani", "phone": "+966 50 112 3403", "base": "South/East Jeddah (Al Naseem)", "lat": 21.5150, "lon": 39.2350},
]

STRAY_CONDITIONS = {
    "Injured / Bleeding": ("heavy bleeding injured wound", "Critical"),
    "Trapped / Stuck": ("trapped stuck unable to move", "Critical"),
    "Difficulty Breathing / Collapse": ("struggling to breathe collapsed", "Critical"),
    "Sick / Weak": ("weakness tiredness loss of appetite", "High"),
    "Newborn / Orphaned": ("weakness cold dehydration", "High"),
    "Appears Healthy but Lost": ("", "Medium"),
}

CATEGORY = {
    **{s: "small" for s in ["dog", "cat", "rabbit", "hamster", "fox", "snake", "turtle"]},
    **{s: "large" for s in ["cow", "buffalo", "sheep", "goat", "horse", "pig", "donkey", "mule", "deer", "elk", "wapiti", "reindeer", "moose", "elephant"]},
    **{s: "exotic" for s in ["chicken", "duck", "fowl", "bird", "lion", "tiger", "monkey", "wolf", "hyena", "mammal"]},
}

def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.asin(math.sqrt(a)), 2)

def google_maps_url(dest_lat, dest_lon, origin_lat=None, origin_lon=None):
    if origin_lat is not None and origin_lon is not None:
        return f"https://www.google.com/maps/dir/?api=1&origin={origin_lat},{origin_lon}&destination={dest_lat},{dest_lon}&travelmode=driving"
    return f"https://www.google.com/maps/search/?api=1&query={dest_lat},{dest_lon}"

def resolve_coordinates(area=None, lat=None, lon=None):
    if lat is not None and lon is not None:
        return float(lat), float(lon), f"Live GPS ({lat:.5f}, {lon:.5f})"
    if area in JEDDAH_DISTRICTS:
        d_lat, d_lon = JEDDAH_DISTRICTS[area]
        return d_lat, d_lon, f"{area}, Jeddah"
    d_lat, d_lon = JEDDAH_DISTRICTS["Al Aziziyah / Central Jeddah"]
    return d_lat, d_lon, "Central Jeddah"

def assign_nearest_unit(target_lat, target_lon):
    best = None
    for u in JEDDAH_UNITS:
        dist = haversine_km(u["lat"], u["lon"], target_lat, target_lon)
        if best is None or dist < best["distance_km"]:
            eta = max(2, int(round((dist / 40.0) * 60 + 2)))
            best = {
                **u,
                "start_lat": u["lat"],
                "start_lon": u["lon"],
                "curr_lat": u["lat"],
                "curr_lon": u["lon"],
                "distance_km": dist,
                "remaining_km": dist,
                "eta_min": eta,
            }
    return best

def find_clinics(species, area=None, lat=None, lon=None, emergency_only=False):
    cat = CATEGORY.get(species, "small")
    u_lat, u_lon, _ = resolve_coordinates(area, lat, lon)
    results = []

    for c in JEDDAH_CLINICS:
        if cat not in c["caps"] and cat != "large":
            continue
        if emergency_only and not c["emergency_24h"]:
            continue

        dist_km = haversine_km(u_lat, u_lon, c["lat"], c["lon"])
        eta_min = max(4, int(round((dist_km / 35.0) * 60 + 3)))
        status = "24/7 Emergency Available" if c["emergency_24h"] else "Regular Hours - Call Ahead"

        results.append({
            "distance_km": dist_km,
            "eta_min": eta_min,
            "name": c["name"],
            "district": c["district"],
            "address": c["address"],
            "status": status,
            "emergency_24h": c["emergency_24h"],
            "phone": c["phone"],
            "services": c["services"],
            "rating": c["rating"],
            "lat": c["lat"],
            "lon": c["lon"],
            "maps_url": google_maps_url(c["lat"], c["lon"], u_lat, u_lon),
        })

    if not results and emergency_only:
        return find_clinics(species, area=area, lat=lat, lon=lon, emergency_only=False)

    results.sort(key=lambda x: (not x["emergency_24h"] if emergency_only else False, x["distance_km"]))
    return results

# ---------- D) In-memory Case, Stray Rescue & Dispatch Store (Zero SQL) ----------
AUDIT, CASES = [], {}

def log(case_id, event, **kw):
    AUDIT.append({"time": dt.datetime.now().isoformat(timespec="seconds"), "case_id": case_id, "event": event, **kw})

def draft_priority(urgent, risk):
    if urgent:
        return "Critical"
    if risk["label"] == "Dangerous":
        return "High" if (risk["p"] or 0) >= 0.7 else "Medium"
    if risk["label"] == "Not dangerous":
        return "Low"
    return "Unknown"

def assess(species, text, picked, temp, age, area, phone="", case_id=None, lat=None, lon=None):
    species = FIX.get(norm(species), norm(species))
    syms = sorted(set(extract_symptoms(text)) | {SYN.get(norm(s), norm(s)) for s in (picked or [])})
    urgent = safety_check(species, syms, text, temp)
    risk = risk_assessment(syms)
    pri = draft_priority(urgent, risk)

    if urgent:
        level, note = "EMERGENCY", "A safety rule fired. Treat as an emergency."
    elif risk["label"] == "Dangerous":
        level, note = "EMERGENCY", "The risk model rates this as dangerous."
    elif risk["label"] == "Not dangerous":
        level, note = "POSSIBLY NOT AN EMERGENCY", "Low confidence. If the animal gets worse, treat it as an emergency."
    else:
        level, note = "UNAVAILABLE", "Not enough recognised information. Please add more symptoms or call a vet."

    u_lat, u_lon, loc_label = resolve_coordinates(area, lat, lon)
    new = case_id is None
    cid = case_id or "VET-" + uuid.uuid4().hex[:8].upper()
    ver = (CASES[cid]["version"] + 1) if cid in CASES else 1

    unit = CASES[cid]["dispatch_unit"] if (cid in CASES and "dispatch_unit" in CASES[cid]) else assign_nearest_unit(u_lat, u_lon)
    d_status = CASES[cid]["dispatch_status"] if (cid in CASES and "dispatch_status" in CASES[cid]) else ("Dispatching" if level == "EMERGENCY" else "Standby")

    rec = dict(
        case_id=cid, case_type="Owner Emergency", version=ver,
        time=dt.datetime.now().isoformat(timespec="seconds"),
        species=species, symptoms=syms, temp=temp, age=age, area=area,
        lat=u_lat, lon=u_lon, location_label=loc_label, gps_used=(lat is not None and lon is not None),
        urgent_reasons=urgent, p_dangerous=risk["p"], level=level, draft_priority=pri,
        vet_priority=CASES.get(cid, {}).get("vet_priority"),
        vet_notes=CASES.get(cid, {}).get("vet_notes", ""),
        contact_given=bool(phone), system=VERSION,
        dispatch_unit=unit, dispatch_status=d_status, dispatch_progress=0.15 if d_status == "Dispatching" else 0.0,
    )
    CASES[cid] = rec
    log(cid, "created" if new else "updated", version=ver, level=level, priority=pri, urgent=len(urgent), location=loc_label)

    rec["note"] = note
    rec["guidance"] = retrieve_guidance(syms, text)
    rec["clinics"] = find_clinics(species, area=area, lat=lat, lon=lon, emergency_only=(level == "EMERGENCY"))
    rec["questions"] = follow_up_questions(species, syms, text, temp)
    rec["phone_kept_local"] = phone
    return rec

def report_stray(species, condition, description, area, reporter_name="", reporter_phone="", urgent_flag=False, lat=None, lon=None):
    """Create a stray animal rescue case with GPS routing and Jeddah unit dispatch."""
    species = FIX.get(norm(species), norm(species))
    cond_text, base_pri = STRAY_CONDITIONS.get(condition, ("", "High"))
    combined_text = f"{cond_text} {description}".strip()
    syms = sorted(set(extract_symptoms(combined_text)))
    urgent = safety_check(species, syms, combined_text, None)
    risk = risk_assessment(syms)

    if urgent_flag or urgent or base_pri == "Critical":
        level = "EMERGENCY"
        pri = "Critical"
    elif risk["label"] == "Dangerous" or base_pri == "High":
        level = "EMERGENCY"
        pri = "High"
    else:
        level = "POSSIBLY NOT AN EMERGENCY"
        pri = "Medium"

    u_lat, u_lon, loc_label = resolve_coordinates(area, lat, lon)
    cid = "STRAY-" + uuid.uuid4().hex[:6].upper()
    unit = assign_nearest_unit(u_lat, u_lon)

    rec = dict(
        case_id=cid, case_type="Stray Rescue", version=1,
        time=dt.datetime.now().isoformat(timespec="seconds"),
        species=species, condition=condition, description=description,
        symptoms=syms, temp=None, age="unknown", area=area,
        lat=u_lat, lon=u_lon, location_label=loc_label, gps_used=(lat is not None and lon is not None),
        urgent_reasons=urgent + (["Reporter marked immediate danger"] if urgent_flag else []),
        p_dangerous=risk["p"], level=level, draft_priority=pri,
        vet_priority=None, vet_notes="",
        reporter_name=reporter_name or "Anonymous Citizen",
        contact_given=bool(reporter_phone), phone_kept_local=reporter_phone,
        system=VERSION,
        dispatch_unit=unit, dispatch_status="Dispatching", dispatch_progress=0.15,
    )
    rec["note"] = f"Stray {species} reported ({condition}) at {loc_label}."
    rec["guidance"] = retrieve_guidance(syms, combined_text)
    rec["clinics"] = find_clinics(species, area=area, lat=lat, lon=lon, emergency_only=(pri == "Critical"))
    rec["questions"] = [
        "Is the animal near moving traffic in Jeddah?",
        "Can you stay safely nearby until the rescue unit arrives?",
        "Is the animal approachable or aggressive/frightened?",
    ]
    CASES[cid] = rec
    log(cid, "stray_reported", version=1, level=level, priority=pri, condition=condition, location=loc_label)
    return rec

def update_dispatch_status(case_id, new_status, live_amb_lat=None, live_amb_lon=None):
    """Advance ambulance dispatch stage or update live ambulance GPS coordinates."""
    if case_id not in CASES:
        return None
    c = CASES[case_id]
    u = c["dispatch_unit"]
    progress_map = {"Standby": 0.0, "Dispatching": 0.20, "En Route": 0.60, "Arrived": 1.0, "Completed": 1.0}
    c["dispatch_status"] = new_status
    prog = progress_map.get(new_status, c.get("dispatch_progress", 0.2))
    c["dispatch_progress"] = prog

    if live_amb_lat is not None and live_amb_lon is not None:
        u["curr_lat"] = float(live_amb_lat)
        u["curr_lon"] = float(live_amb_lon)
    else:
        u["curr_lat"] = round(u["start_lat"] + (c["lat"] - u["start_lat"]) * prog, 6)
        u["curr_lon"] = round(u["start_lon"] + (c["lon"] - u["start_lon"]) * prog, 6)

    rem_km = 0.0 if new_status in ("Arrived", "Completed") else haversine_km(u["curr_lat"], u["curr_lon"], c["lat"], c["lon"])
    eta_min = 0 if rem_km == 0 else max(1, int(round((rem_km / 40.0) * 60 + 1)))
    u["remaining_km"] = rem_km
    u["eta_min"] = eta_min
    log(case_id, "dispatch_update", status=new_status, remaining_km=rem_km, eta_min=eta_min)
    return c

def explain(rec):
    s = ", ".join(rec["symptoms"]) or "none recognised"
    if rec.get("case_type") == "Stray Rescue":
        return f"Stray {rec['species']} reported ({rec.get('condition', 'in need')}) at {rec['location_label']}. Nearest Jeddah unit {rec['dispatch_unit']['unit_id']} assigned."
    if rec["level"] == "EMERGENCY":
        why = "; ".join(rec["urgent_reasons"]) if rec["urgent_reasons"] else f"the model estimates a risk of {rec['p_dangerous']:.0%}"
        return f"Signs noted: {s}. This is treated as an emergency because {why}. Please contact a vet in Jeddah now."
    if rec["level"] == "POSSIBLY NOT AN EMERGENCY":
        return f"Signs noted: {s}. No urgent warning sign was found and the estimated risk is low ({rec['p_dangerous']:.0%}), but this is a low-confidence result. Watch the animal and see a vet if anything changes."
    return f"Signs noted: {s}. There is not enough recognised information to estimate the risk. Please add details or call a vet."

def vet_review(case_id, priority, notes, vet_name="vet"):
    if case_id not in CASES:
        return "Unknown case id."
    c = CASES[case_id]
    c["version"] += 1
    c["vet_priority"] = priority
    c["vet_notes"] = notes
    log(case_id, "vet_review", version=c["version"], priority=priority, by=vet_name)
    return f"Saved. Case {case_id} is now version {c['version']}."

def save_audit(path="audit_log.csv"):
    pd.DataFrame(AUDIT).to_csv(path, index=False)
    return path

def cv_eval(make, use_added, seeds=5):
    rows = []
    for sd in range(seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=sd).split(X_real, y_real):
            Xt, yt = X_real.iloc[tr], y_real[tr]
            if use_added:
                Xt, yt = pd.concat([Xt, X_added], ignore_index=True), np.r_[yt, y_added]
            m = make().fit(Xt, yt)
            p = m.predict_proba(X_real.iloc[te])[:, 1] if hasattr(m, "predict_proba") and len(m.classes_) > 1 else np.full(len(te), float(m.predict(X_real.iloc[te][:1])[0]))
            red = np.array([any(q in s for s in real["symptoms"].iloc[i] for q in RED_PATTERNS) for i in te])
            rows.append((y_real[te], p, red))
    y = np.concatenate([r[0] for r in rows])
    p = np.concatenate([r[1] for r in rows])
    red = np.concatenate([r[2] for r in rows])
    flag = (p >= RISK_CUTOFF) | red
    return {
        "emergencies missed": f"{((y == 1) & ~flag).sum()/seeds:.1f} of {(y == 1).sum()//seeds}",
        "not-emergency found": f"{((y == 0) & ~flag).sum()/seeds:.1f} of {(y == 0).sum()//seeds}",
    }

cands = {
    "Majority baseline": lambda: DummyClassifier(strategy="prior"),
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest (final model)": lambda: RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced_subsample", random_state=0, n_jobs=-1),
}

def run_validation():
    return pd.DataFrame({k: cv_eval(f, True) for k, f in cands.items()}).T
