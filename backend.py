import pandas as pd, numpy as np, warnings
from collections import Counter
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
warnings.filterwarnings("ignore")

import os
PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "animal_condition_merged.csv")   # merged dataset
RISK_CUTOFF = 0.30                               # "Not dangerous" only if P(dangerous) is below this value

# ---------- 1) load + clean ----------
raw = pd.read_csv(PATH); raw.columns = raw.columns.str.strip().str.lower()
if "source" not in raw.columns: raw["source"] = "original"
sc = [f"symptoms{i}" for i in range(1, 6)]
EMPTY = {"", "none", "nan", "n/a", "na", "-", "null", "no symptom", "no symptoms"}
norm = lambda x: " ".join(str(x).strip().lower().replace("_", " ").replace("-", " ").split())
SYN = {"severe swellimg": "severe swelling", "high moratality": "high mortality", "pains": "pain",
       "anorexia": "loss of appetite", "labored breathing": "breathing difficulty",
       "heavy breathing": "breathing difficulty", "difficulty in breathing": "breathing difficulty",
       "diffculty breathing": "breathing difficulty", "difficultty in breathing": "breathing difficulty",
       "difficulty breathing": "breathing difficulty"}

SYN.update({
    # spelling / duplicate fixes found in the dropdown
    "abdminal pain": "abdominal pain", "abdonormal pain": "abdominal pain", "abdonormal discomfort": "abdominal discomfort",
    "anaemia": "anemia", "aneamia": "anemia", "abnormalalities": "abnormalities", "anversion to light": "aversion to light",
    "blood on faces": "blood in stool", "blood in faces": "blood in stool", "blood stool": "blood in stool",
    "bloody diarhhea": "bloody diarrhea", "despression": "depression", "diarrhoea": "diarrhea",
    "difficulty in swallowing": "difficulty swallowing", "diffulty swallowing": "difficulty swallowing",
    "difficult in walking": "difficulty walking", "difficulty in walking": "difficulty walking", "difficulty in walk": "difficulty walking",
    "difficulty breating": "breathing difficulty", "tachypea": "tachypnea",
    "decrease appetite": "loss of appetite", "decreased appetite": "loss of appetite", "lack of appetite": "loss of appetite",
    "loss of appettite": "loss of appetite", "loss od appetite": "loss of appetite", "inappetence": "loss of appetite", "inappentence": "loss of appetite",
    "discharge from eye": "eye discharge", "discharge from eyes": "eye discharge", "eye disharge": "eye discharge", "eye discharges": "eye discharge",
    "occular discharge": "ocular discharge", "dizzines": "dizziness", "dull ness": "dullness", "facial swelling,": "facial swelling",
    "excession salivation": "excessive salivation", "excess salivation": "excessive salivation", "salivating": "excessive salivation", "salivation": "excessive salivation",
    "fluffed feather": "ruffled feathers", "fluffed feathers": "ruffled feathers", "grinding of teeth": "grinding teeth", "head ache": "headache",
    "high body temperaure": "high body temperature", "hyperaestesia": "hyperesthesia", "join pains": "joint pain", "lesions": "lesion",
    "muscles ache": "muscle pain", "muscle aches": "muscle pain", "nause": "nausea",
    "nosebleeds": "nosebleed", "nose bleeds": "nosebleed", "oedema": "edema", "pnemonia": "pneumonia", "shaking oh head": "shaking head",
    "scartches": "scratching", "scartch": "scratching", "scratches": "scratching", "scartching": "scratching",
    "shortness of breath.": "shortness of breath", "skin colour change": "skin color change", "skin reashes": "skin rashes",
    "sweat": "sweats", "tremor": "tremors", "ulcers": "ulcer", "vomitting": "vomiting", "watery eyes": "watery eye", "week pulse": "weak pulse",
    "weightloss": "weight loss", "swolling of joint": "swelling of joints", "swelling on joints": "swelling of joints",
    "lathargy": "lethargy", "weekness": "weakness", "seizuers": "seizures", "legness": "lameness", "fatique": "fatigue",
    "listless": "listlessness", "rapid heartbeats": "rapid heart rate", "tear produce": "tear production",
    "itches": "itching", "itchiness": "itching", "bleeding wounds": "bleeding from wounds", "bloody urine": "blood in urine",
    "drop in milk production": "decrease in milk production", "changed gait": "change in gait", "thivk skin": "thick skin",
})

df = raw.dropna(subset=["dangerous"]).copy()
for c in ["animalname", "dangerous"] + sc: df[c] = df[c].map(norm)
df["emergency"] = (df["dangerous"] == "yes").astype(int)            # 1 = Dangerous (emergency), 0 = not dangerous
df["symptoms"] = df.apply(lambda r: tuple(sorted({SYN.get(r[c], r[c]) for c in sc} - EMPTY)), axis=1)
df["group"] = df["symptoms"].map("|".join)
df["is_added"] = (df["source"].astype(str).str.lower() == "added").astype(int)
df = (df.sort_values(["emergency", "is_added"], ascending=[False, True])
        .drop_duplicates("group").reset_index(drop=True))             # same symptom set = one row
real  = df[df.is_added == 0].reset_index(drop=True)                   # rows used for validation
added = df[df.is_added == 1].reset_index(drop=True)                   

# ---------- 2) features + model (Random Forest) ----------
ALL = {s for t in df["symptoms"] for s in t}                          # every known symptom
cnt = Counter(s for t in real["symptoms"] for s in t)
keep = sorted(s for s, c in cnt.items() if c >= 3)                    # symptoms the model can use
mlb = MultiLabelBinarizer(classes=keep).fit([keep])
encode = lambda sets: pd.DataFrame(mlb.transform([tuple(s for s in t if s in keep) for t in sets]), columns=keep)
X_real, X_added = encode(real["symptoms"]), encode(added["symptoms"])
y_real, y_added = real["emergency"].values, added["emergency"].values
model = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample",
                               random_state=0, n_jobs=-1).fit(pd.concat([X_real, X_added], ignore_index=True),
                                                              np.r_[y_real, y_added])

FIX = {"dogs": "dog", "goats": "goat", "pigs": "pig", "mules": "mule", "moos": "moose", "cattle": "cow",
       "buffaloes": "buffalo", "hyaenas": "hyena", "wolves": "wolf", "birds": "bird", "other birds": "bird",
       "black tailed deer": "deer", "white tailed deer": "deer", "mule deer": "deer", "sika deer": "deer"}
SPECIES = sorted({FIX.get(a, a) for a in real["animalname"]})

# ---------- 3) safety rules (the veterinarian should review these lists) ----------
import re
RED_PATTERNS = ["seizure", "convuls", "bleed", "blood", "paraly", "breathing difficulty",
                "dyspnea", "death", "stumbling", "epistaxis", "abortion"]            # matched inside known symptoms
URGENT_TEXT = [r"collaps", r"unconscious", r"not breathing", r"(can'?t|cannot|unable to) breathe",
               r"struggling to breathe", r"gasping", r"(can'?t|cannot|unable to) stand", r"poison",
               r"hit by (a )?car", r"chok(e|ing)", r"\bfits?\b", r"seizure", r"convuls",
               r"won'?t stop bleeding", r"heavy bleeding", r"bleeding a lot"]       # matched inside the owner's own words
TEMP_RANGE_F = {"dog": (101.0, 102.5), "cat": (100.5, 102.5), "cow": (100.4, 102.8), "buffalo": (100.4, 102.8),
                "sheep": (100.9, 103.8), "goat": (101.5, 103.5), "horse": (99.0, 101.5), "pig": (101.8, 103.6),
                "rabbit": (101.0, 103.0), "chicken": (105.0, 107.0)}                  # approximate, vet to confirm

def safety_check(species, symptoms, text="", temp=None):
    """Runs first, never waits for the model. Returns a list of urgent reasons (empty = none found)."""
    why = []
    why += [f"urgent sign: {s}" for s in symptoms if any(p in s for p in RED_PATTERNS)]
    t = (text or "").lower().replace("\u2019", "'")
    why += [f"urgent wording in the report: '{m.group(0)}'" for p in URGENT_TEXT for m in [re.search(p, t)] if m]
    r = TEMP_RANGE_F.get(species)
    if temp is not None and r:
        if temp >= r[1] + 1.5: why.append(f"high temperature {temp}F (normal {r[0]}-{r[1]}F for {species})")
        if temp <= r[0] - 2.0: why.append(f"low temperature {temp}F (normal {r[0]}-{r[1]}F for {species})")
    return list(dict.fromkeys(why))

def risk_assessment(symptoms):
    """Binary risk from the model, or 'unavailable' when the inputs are not enough."""
    known = [s for s in symptoms if s in ALL]
    usable = [s for s in known if s in keep]
    if not known or not usable:
        return {"label": "Unavailable", "p": None, "used": usable}
    p = float(model.predict_proba(encode([tuple(usable)]))[0, 1])
    return {"label": "Dangerous" if p >= RISK_CUTOFF else "Not dangerous", "p": p, "used": usable}


import re, json, uuid, datetime as dt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
VERSION = "prototype-1.0 (offline, no external AI)"

# ---------- A) local symptom extractor (replaces the GPT adapter; runs fully offline) ----------
OWNER_WORDS = {"throwing up": "vomiting", "threw up": "vomiting", "puking": "vomiting", "vomit": "vomiting",
  "runny stool": "diarrhea", "loose stool": "diarrhea", "diarrhoea": "diarrhea", "not eating": "loss of appetite",
  "won't eat": "loss of appetite", "off food": "loss of appetite", "no appetite": "loss of appetite",
  "can't breathe": "breathing difficulty", "cannot breathe": "breathing difficulty", "hard to breathe": "breathing difficulty",
  "struggling to breathe": "breathing difficulty", "panting heavily": "breathing difficulty", "gasping": "breathing difficulty",
  "fits": "seizures", "fitting": "seizures", "convulsing": "seizures", "bleeding": "bleeding", "blood": "bleeding",
  "scratching a lot": "scratching", "itchy": "itching", "tired": "tiredness", "lethargic": "tiredness", "weak": "weakness",
  "limp": "limping", "lame": "limping", "high temperature": "fever", "hot": "fever", "coughing": "cough",
  "swollen belly": "bloat", "bloated": "bloat", "shaking head": "shaking head", "sneezing": "sneezing"}
def extract_symptoms(text):
    t = " " + (text or "").lower().replace("_", " ") + " "
    found = {SYN.get(s, s) for s in ALL if re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", t)}
    found |= {SYN.get(v, v) for k, v in OWNER_WORDS.items() if k in t}
    return sorted(s for s in found if s in ALL)

def follow_up_questions(species, symptoms, text, temp):
    q = []
    if not any(p in s for s in symptoms for p in ["breath", "dyspnea"]): q.append("Is the animal breathing normally (no gasping, no open-mouth breathing)?")
    if not any("bleed" in s or "blood" in s for s in symptoms): q.append("Is there any bleeding or blood in stool, urine or vomit?")
    if not any("seiz" in s or "convuls" in s for s in symptoms): q.append("Has the animal had a fit, collapse or loss of consciousness?")
    if temp is None: q.append("Can you take the temperature? (Enter it in °F)")
    q.append("Since when are the signs present, and are they getting worse?")
    return q[:4]

# ---------- B) approved knowledge base (SAMPLE entries - the veterinarian must review/replace) ----------
KB = [("Seizures / convulsions", "Keep the animal away from hazards and do not put anything in its mouth. Keep it quiet and warm and go to a vet immediately.", "seizure fits convulsions shaking collapse"),
      ("Breathing difficulty", "Keep the animal calm, avoid stress and heat, and get to a vet immediately. Do not force food or water.", "breathing difficulty gasping panting dyspnea cough"),
      ("Bleeding", "Apply gentle direct pressure with a clean cloth. Do not remove soaked cloth, add more on top. Go to a vet.", "bleeding blood wound nosebleed"),
      ("Vomiting and diarrhea", "Offer small amounts of water. Dehydration can develop quickly in young or small animals - contact a vet if it continues or there is blood.", "vomiting diarrhea loose stool dehydration"),
      ("Fever", "Provide shade and water. Do not give human medicine. A vet should check a persistent or high fever.", "fever high temperature hot weakness"),
      ("Mild skin or eye irritation", "Prevent scratching, keep the area clean and watch for change. Book a routine vet visit if it continues.", "itching scratching skin rashes eye discharge watery eye hair loss lesion"),
      ("Bloat", "A swollen hard belly with discomfort can be life-threatening in many species. Go to a vet immediately.", "bloat swollen belly distended abdomen")]
_tf = TfidfVectorizer().fit([k[2] + " " + k[0] for k in KB]); _kb = _tf.transform([k[2] + " " + k[0] for k in KB])
KB_MIN_SIM = 0.15
def retrieve_guidance(symptoms, text):
    q = _tf.transform([" ".join(symptoms) + " " + (text or "")])
    s = cosine_similarity(q, _kb)[0]; i = int(s.argmax())
    if s[i] < KB_MIN_SIM: return None
    return {"topic": KB[i][0], "text": KB[i][1], "score": round(float(s[i]), 2)}

# ---------- C) resource coordination (FICTIONAL placeholder clinics - replace with a real directory) ----------
CLINICS = [("Demo Pet Clinic A", "Riyadh-North", {"small"}, True, "+000-0000-001"),
           ("Demo Large Animal Hospital B", "Riyadh-East", {"large", "small"}, True, "+000-0000-002"),
           ("Demo Farm Vet Unit C", "Riyadh-South", {"large"}, None, "+000-0000-003"),
           ("Demo 24h Emergency Clinic D", "Riyadh-Center", {"small", "large", "exotic"}, True, "+000-0000-004"),
           ("Demo Bird & Exotic Clinic E", "Riyadh-West", {"exotic", "small"}, False, "+000-0000-005")]
AREAS = ["Riyadh-North", "Riyadh-East", "Riyadh-South", "Riyadh-Center", "Riyadh-West"]
TRAVEL = {a: {b: (0 if a == b else 10 + 7 * abs(i - j)) for j, b in enumerate(AREAS)} for i, a in enumerate(AREAS)}   # demo minutes
CATEGORY = {**{s: "small" for s in ["dog", "cat", "rabbit", "hamster", "fox", "snake", "turtle"]},
            **{s: "large" for s in ["cow", "buffalo", "sheep", "goat", "horse", "pig", "donkey", "mule", "deer", "elk", "wapiti", "reindeer", "moose", "elephant"]},
            **{s: "exotic" for s in ["chicken", "duck", "fowl", "bird", "lion", "tiger", "monkey", "wolf", "hyena", "mammal"]}}
def find_clinics(species, area):
    cat = CATEGORY.get(species, "small"); out = []
    for n, a, caps, avail, ph in CLINICS:
        if cat not in caps or avail is False: continue
        out.append((TRAVEL[area][a] if area in TRAVEL else 99, n, a, "available now" if avail else "availability unconfirmed - call first", ph))
    return sorted(out)

# ---------- D) assessment + case record ----------
AUDIT, CASES = [], {}
def log(case_id, event, **kw): AUDIT.append({"time": dt.datetime.now().isoformat(timespec="seconds"), "case_id": case_id, "event": event, **kw})

def draft_priority(urgent, risk):
    if urgent: return "Critical"
    if risk["label"] == "Dangerous": return "High" if (risk["p"] or 0) >= 0.7 else "Medium"
    if risk["label"] == "Not dangerous": return "Low"
    return "Unknown"

def assess(species, text, picked, temp, age, area, phone="", case_id=None):
    """Full pipeline. Nothing here is sent outside this notebook (no phone, no location)."""
    species = FIX.get(norm(species), norm(species))
    syms = sorted(set(extract_symptoms(text)) | {SYN.get(norm(s), norm(s)) for s in (picked or [])})
    urgent = safety_check(species, syms, text, temp)                      # rules first
    risk = risk_assessment(syms)
    pri = draft_priority(urgent, risk)
    if urgent: level, note = "EMERGENCY", "A safety rule fired. Treat as an emergency."
    elif risk["label"] == "Dangerous": level, note = "EMERGENCY", "The risk model rates this as dangerous."
    elif risk["label"] == "Not dangerous": level, note = "POSSIBLY NOT AN EMERGENCY", "Low confidence. If the animal gets worse, treat it as an emergency."
    else: level, note = "UNAVAILABLE", "Not enough recognised information. Please add more symptoms or call a vet."
    unknown_words = [] if syms else ["no known symptom recognised in the report"]
    new = case_id is None; cid = case_id or "VET-" + uuid.uuid4().hex[:8].upper()
    ver = (CASES[cid]["version"] + 1) if cid in CASES else 1
    rec = dict(case_id=cid, version=ver, time=dt.datetime.now().isoformat(timespec="seconds"), species=species, symptoms=syms,
               temp=temp, age=age, area=area, urgent_reasons=urgent, p_dangerous=risk["p"], level=level, draft_priority=pri,
               vet_priority=CASES.get(cid, {}).get("vet_priority"), vet_notes=CASES.get(cid, {}).get("vet_notes", ""),
               contact_given=bool(phone), system=VERSION)
    CASES[cid] = rec; log(cid, "created" if new else "updated", version=ver, level=level, priority=pri, urgent=len(urgent))
    rec["note"] = note; rec["guidance"] = retrieve_guidance(syms, text)
    rec["clinics"] = find_clinics(species, area) if level in ("EMERGENCY", "UNAVAILABLE") or pri in ("Medium", "High", "Critical") else []
    rec["questions"] = follow_up_questions(species, syms, text, temp)
    rec["phone_kept_local"] = phone
    return rec

def explain(rec):
    """Template explanation in simple words (replaces the GPT explanation)."""
    s = ", ".join(rec["symptoms"]) or "none recognised"
    if rec["level"] == "EMERGENCY":
        why = "; ".join(rec["urgent_reasons"]) if rec["urgent_reasons"] else f"the model estimates a risk of {rec['p_dangerous']:.0%}"
        return f"Signs noted: {s}. This is treated as an emergency because {why}. Please contact a vet now."
    if rec["level"] == "POSSIBLY NOT AN EMERGENCY":
        return f"Signs noted: {s}. No urgent warning sign was found and the estimated risk is low ({rec['p_dangerous']:.0%}), but this is a low-confidence result. Watch the animal and see a vet if anything changes."
    return f"Signs noted: {s}. There is not enough recognised information to estimate the risk. Please add details or call a vet."

def vet_review(case_id, priority, notes, vet_name="vet"):
    if case_id not in CASES: return "Unknown case id."
    c = CASES[case_id]; c["version"] += 1; c["vet_priority"] = priority; c["vet_notes"] = notes
    log(case_id, "vet_review", version=c["version"], priority=priority, by=vet_name); return f"Saved. Case {case_id} is now version {c['version']}."

def save_audit(path="audit_log.csv"):
    pd.DataFrame(AUDIT).to_csv(path, index=False); return path


from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
def cv_eval(make, use_added, seeds=5):
    rows = []
    for sd in range(seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=sd).split(X_real, y_real):
            Xt, yt = X_real.iloc[tr], y_real[tr]
            if use_added: Xt, yt = pd.concat([Xt, X_added], ignore_index=True), np.r_[yt, y_added]
            m = make().fit(Xt, yt)
            p = m.predict_proba(X_real.iloc[te])[:, 1] if hasattr(m, "predict_proba") and len(m.classes_) > 1 else np.full(len(te), float(m.predict(X_real.iloc[te][:1])[0]))
            red = np.array([any(q in s for s in real["symptoms"].iloc[i] for q in RED_PATTERNS) for i in te])
            rows.append((y_real[te], p, red))
    y = np.concatenate([r[0] for r in rows]); p = np.concatenate([r[1] for r in rows]); red = np.concatenate([r[2] for r in rows])
    flag = (p >= RISK_CUTOFF) | red
    return {"emergencies missed": f"{((y == 1) & ~flag).sum()/seeds:.1f} of {(y == 1).sum()//seeds}",
            "not-emergency found": f"{((y == 0) & ~flag).sum()/seeds:.1f} of {(y == 0).sum()//seeds}"}

cands = {"Majority baseline": lambda: DummyClassifier(strategy="prior"),
         "Logistic Regression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
         "Random Forest (final model)": lambda: RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced_subsample", random_state=0, n_jobs=-1)}

def run_validation():
    res = pd.DataFrame({k: cv_eval(f, True) for k, f in cands.items()}).T
    return res
