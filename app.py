import pandas as pd
import streamlit as st
from streamlit_geolocation import streamlit_geolocation
import backend as B

st.set_page_config(page_title="VetCare Jeddah — Animal Condition Classifier", page_icon="🐾", layout="centered")
st.markdown("""<style>
.block-container{max-width:900px;padding-top:1rem}
.hero{text-align:center;padding:1.5rem 1.2rem;background:linear-gradient(135deg,#0f172a,#1d4ed8);color:#fff;border-radius:16px;margin-bottom:1.1rem;box-shadow:0 4px 14px rgba(29,78,216,0.18)}
.hero h1{color:#fff;margin:.2rem 0;font-size:1.95rem;font-weight:800} .hero p{margin:0;opacity:.92;font-size:1.02rem}
.big{border-radius:14px;padding:1.15rem 1.35rem;margin:.7rem 0;border-left:10px solid var(--c);background:var(--b)}
.big .t{font-size:1.55rem;font-weight:800;color:var(--c)} .big .s{font-size:1rem;color:#1e293b;margin-top:.3rem}
.clinic-card{background:#f8fafc;border:1px solid #e2e8f0;border-left:5px solid #2563eb;border-radius:12px;padding:0.95rem 1.15rem;margin-bottom:0.75rem}
.unit-card{background:#fef2f2;border:1px solid #fecaca;border-left:5px solid #dc2626;border-radius:12px;padding:0.9rem 1.15rem;margin:0.7rem 0;color:#7f1d1d}
.chip{display:inline-block;background:#e0e7ff;color:#1e3a8a;padding:3px 10px;border-radius:999px;font-size:0.85rem;font-weight:600;margin:2px 4px 2px 0}
.stButton>button{border-radius:10px;font-weight:600}
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("page", "home")
ss.setdefault("case", None)
ss.setdefault("gps_lat", None)
ss.setdefault("gps_lon", None)
ss.setdefault("gps_acc", None)

def go(p):
    ss.page = p

EMERG = {
    "Select quick preset (or describe below)": "",
    "Difficulty breathing": "struggling to breathe",
    "Seizure / fits": "had a seizure",
    "Heavy bleeding": "heavy bleeding",
    "Collapsed / cannot stand": "collapsed cannot stand",
    "Suspected poisoning": "possible poison",
    "Vomiting or diarrhea": "vomiting and diarrhea",
    "Skin itching / rash": "itching scratching skin rashes",
    "Eye discharge / watery eye": "watery eye eye discharge",
    "Loss of appetite / tired": "loss of appetite tiredness",
}

LEVEL = {
    "EMERGENCY": ("#b91c1c", "#fef2f2", "🚨 EMERGENCY CONDITION", "Immediate veterinary care in Jeddah is recommended."),
    "POSSIBLY NOT AN EMERGENCY": ("#15803d", "#f0fdf4", "✅ NON-EMERGENCY CONDITION", "Low predicted risk. Monitor closely and visit a clinic if signs worsen."),
    "UNAVAILABLE": ("#475569", "#f1f5f9", "❓ INSUFFICIENT SYMPTOMS", "Add more symptoms from the list or consult a veterinarian."),
}

st.markdown(
    "<div class='hero'><div style='font-size:2.1rem'>🐾</div>"
    "<h1>VetCare Jeddah — Animal Condition Classifier</h1>"
    "<p>Machine Learning Symptom Triage & Nearest Veterinary Clinic Routing</p></div>",
    unsafe_allow_html=True,
)

nav_items = [
    ("home", "🏠 Home"),
    ("report", "🚨 Classify Case"),
    ("clinics", "🏥 Jeddah Clinics"),
    ("vet", "📊 Model & Vet"),
]
nav = st.columns(len(nav_items))
for c, (k, label) in zip(nav, nav_items):
    c.button(label, on_click=go, args=(k,), use_container_width=True, type="primary" if ss.page == k else "secondary")
st.divider()

def gps_widget(key_suffix=""):
    col1, col2 = st.columns([1, 2.3])
    with col1:
        st.caption("📡 Live Browser GPS")
        loc = streamlit_geolocation()
    with col2:
        if loc and loc.get("latitude") is not None and loc.get("longitude") is not None:
            ss.gps_lat = float(loc["latitude"])
            ss.gps_lon = float(loc["longitude"])
            ss.gps_acc = loc.get("accuracy")
        if ss.gps_lat is not None and ss.gps_lon is not None:
            acc_txt = f" (±{int(ss.gps_acc)}m)" if ss.gps_acc else ""
            st.success(f"📍 **GPS Active:** `{ss.gps_lat:.5f}, {ss.gps_lon:.5f}`{acc_txt}")
            if st.button("Use District Instead", key=f"clear_gps_{key_suffix}"):
                ss.gps_lat = None
                ss.gps_lon = None
                ss.gps_acc = None
                st.rerun()
        else:
            st.info("Click the target icon to share live GPS, or pick a Jeddah district below.")

def render_clinic_card(c):
    badge = "🟢 24/7 Emergency" if c["emergency_24h"] else "🔵 Regular Hours"
    st.markdown(f"""
    <div class='clinic-card'>
        <div style='display:flex;justify-content:space-between;align-items:center;'>
            <strong style='font-size:1.08rem;color:#1e3a8a;'>🏥 {c['name']}</strong>
            <span style='font-weight:700;color:#0f172a;'>🚗 {c['distance_km']} km (~{c['eta_min']} min)</span>
        </div>
        <div style='color:#475569;font-size:0.9rem;margin-top:4px;'>
            📍 {c['address']} ({c['district']}) · ⭐ {c['rating']}/5 · {badge}
        </div>
        <div style='color:#1e293b;font-size:0.9rem;margin-top:4px;'>
            🩺 <strong>Services:</strong> {c['services']}<br>
            📞 <strong>Phone:</strong> {c['phone']}
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.link_button(f"🗺️ Open Directions to {c['name']}", c["maps_url"], use_container_width=True)

def result_view(r):
    col, bg, title, sub = LEVEL[r["level"]]
    st.markdown(
        f"<div class='big' style='--c:{col};--b:{bg}'>"
        f"<div class='t'>{title}</div><div class='s'>{sub}</div></div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Triage Priority", r["vet_priority"] or r["draft_priority"])
    m2.metric("ML Emergency Risk", f"{r['p_dangerous']:.0%}" if r["p_dangerous"] is not None else "N/A")
    m3.metric("Matched Symptoms", len(r["symptoms"]))

    if r["p_dangerous"] is not None:
        st.progress(min(max(float(r["p_dangerous"]), 0.0), 1.0), text=f"Random Forest Emergency Probability: {r['p_dangerous']:.1%}")

    st.write(B.explain(r))

    if r["drivers"]:
        chips = "".join(f"<span class='chip'>{s}</span>" for s in r["drivers"])
        st.markdown(f"**Model Feature Drivers:** {chips}", unsafe_allow_html=True)

    for reason in r["urgent_reasons"]:
        st.error(f"⚠️ {reason}")

    if r["dispatch_unit"]:
        u = r["dispatch_unit"]
        st.markdown(f"""
        <div class='unit-card'>
            <strong>🚑 Nearest Jeddah Emergency Response Unit: {u['unit_id']}</strong><br>
            👤 Driver: {u['driver']} · 📞 {u['phone']}<br>
            📍 Base: {u['base']} · 🚗 Distance: <strong>{u['distance_km']} km</strong> (~{u['eta_min']} min)
        </div>
        """, unsafe_allow_html=True)

    st.subheader("🩹 Immediate Guidance")
    if r["guidance"]:
        st.info(f"**{r['guidance']['topic']}** — {r['guidance']['text']}")
    else:
        st.warning("Monitor the animal closely and contact a licensed veterinarian.")

    if r["clinics"]:
        st.subheader(f"🏥 Nearest Clinics in Jeddah ({r['location_label']})")
        for c in r["clinics"][:3]:
            render_clinic_card(c)
        pts = [{"lat": r["lat"], "lon": r["lon"]}] + [{"lat": c["lat"], "lon": c["lon"]} for c in r["clinics"][:3]]
        st.map(pd.DataFrame(pts), zoom=11)

    with st.expander("📋 Case Details & Follow-Up Questions"):
        st.write(f"**Case ID:** `{r['case_id']}` (v{r['version']}) · **Species:** {r['species'].title()} · **Location:** {r['location_label']}")
        st.write("**Questions a veterinarian may ask:**")
        for q in r["questions"]:
            st.write(f"- {q}")

# ---------- PAGE 1: HOME ----------
if ss.page == "home":
    st.markdown("### Instant AI Triage & Veterinary Decision Support")
    st.write(
        "Enter an animal's species and observed symptoms to classify whether the condition is an **Emergency** "
        "or **Non-Emergency**, receive first-aid guidance, and locate the nearest veterinary clinic in **Jeddah**."
    )
    st.button("🚨  CLASSIFY ANIMAL CONDITION NOW", on_click=go, args=("report",), type="primary", use_container_width=True)

    c1, c2 = st.columns(2)
    c1.button("🏥 Browse Jeddah Clinics", on_click=go, args=("clinics",), use_container_width=True)
    c2.button("📊 View ML Model & Vet Queue", on_click=go, args=("vet",), use_container_width=True)

    st.divider()
    col_a, col_b, col_c = st.columns(3)
    col_a.info("**1. Hybrid Triage**\nCombines red-flag clinical rules with a 300-tree Random Forest model.")
    col_b.info("**2. First-Aid Guidance**\nMatches symptoms to immediate care steps via TF-IDF similarity.")
    col_c.info("**3. Jeddah GPS Routing**\nRanks verified Jeddah clinics by real distance and driving ETA.")

    if ss.case in B.CASES:
        st.divider()
        st.subheader("Latest Classified Case")
        result_view(B.CASES[ss.case])

    st.caption("Research prototype — decision support only; a licensed veterinarian makes the final clinical decision.")

# ---------- PAGE 2: CLASSIFY CASE ----------
elif ss.page == "report":
    st.header("🚨 Classify Animal Condition")
    prev = B.CASES.get(ss.case)

    gps_widget("report")

    with st.form("classify_form"):
        c1, c2 = st.columns(2)
        with c1:
            species = st.selectbox(
                "Animal Species",
                B.SPECIES,
                index=B.SPECIES.index(prev["species"]) if prev else B.SPECIES.index("dog"),
            )
            area = st.selectbox(
                "Jeddah District (if GPS is off)",
                B.AREAS,
                index=B.AREAS.index(prev["area"]) if prev and prev["area"] in B.AREAS else 0,
            )
        with c2:
            kind = st.selectbox("Quick Symptom Preset", list(EMERG))
            age = st.selectbox("Age Group", ["young", "adult", "old"], index=1)

        text = st.text_area(
            "Describe Symptoms in Your Own Words",
            placeholder="e.g., vomiting, diarrhea, loss of appetite since this morning",
            height=90,
        )
        picked = st.multiselect("Or Select Clinical Symptoms Directly", sorted(B.keep))

        with st.expander("Optional Temperature & Contact"):
            temp = st.number_input("Body Temperature in °F (0 = unknown)", 0.0, 115.0, 0.0, step=0.1)
            phone = st.text_input("Owner Phone (kept in session memory only)")

        ok = st.form_submit_button("🔍 Classify Condition", type="primary", use_container_width=True)

    if ok:
        r = B.assess(
            species,
            EMERG[kind] + " " + text,
            picked,
            temp or None,
            age,
            area,
            phone,
            prev["case_id"] if prev else None,
            lat=ss.gps_lat,
            lon=ss.gps_lon,
        )
        ss.case = r["case_id"]

    if ss.case in B.CASES:
        result_view(B.CASES[ss.case])
        st.button("🔄 Start New Classification", on_click=lambda: ss.update(case=None))

# ---------- PAGE 3: JEDDAH CLINICS ----------
elif ss.page == "clinics":
    st.header("🏥 Veterinary Clinics in Jeddah")
    gps_widget("clinics")

    c1, c2, c3 = st.columns([1.2, 1.5, 1])
    with c1:
        sp = st.selectbox("Animal Species", B.SPECIES, index=B.SPECIES.index("dog"))
    with c2:
        ar = st.selectbox("Jeddah District", B.AREAS)
    with c3:
        emerg_only = st.checkbox("24/7 Emergency only", value=False)

    u_lat, u_lon, loc_label = B.resolve_coordinates(ar, ss.gps_lat, ss.gps_lon)
    st.caption(f"Sorted by distance from: **{loc_label}**")

    rows = B.find_clinics(sp, area=ar, lat=ss.gps_lat, lon=ss.gps_lon, emergency_only=emerg_only)
    if rows:
        pts = [{"lat": u_lat, "lon": u_lon}] + [{"lat": c["lat"], "lon": c["lon"]} for c in rows]
        st.map(pd.DataFrame(pts), zoom=11)
        for c in rows:
            render_clinic_card(c)
    else:
        st.info("No matching clinic found. Please call a veterinarian directly.")

# ---------- PAGE 4: MODEL & VET REVIEW ----------
else:
    st.header("📊 ML Model Insights & Vet Review")
    t1, t2, t3 = st.tabs(["🧠 ML Model & Dataset", "🩺 Vet Case Review", "📜 Audit Log"])

    with t1:
        stats = B.dataset_summary()
        st.subheader("Training Dataset (`animal_condition_merged.csv`)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Unique Profiles", stats["unique_symptom_profiles"])
        m2.metric("Emergency Cases", stats["emergency_profiles"])
        m3.metric("Non-Emergency", stats["non_emergency_profiles"])
        m4.metric("Symptom Features", stats["tracked_symptoms"])

        st.subheader("Top Predictive Symptoms (Random Forest Feature Importance)")
        st.bar_chart(B.top_predictive_symptoms(10))
        st.caption(
            "Model: 300-tree Random Forest (`class_weight='balanced_subsample'`, decision threshold = 0.30) "
            "combined with deterministic red-flag safety rules."
        )

    cs = list(B.CASES.values())
    order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3, "Unknown": 4}
    with t2:
        if not cs:
            st.info("No cases classified in this session yet. Use **Classify Case** to test the model.")
        else:
            df_cases = pd.DataFrame([
                dict(
                    Case=x["case_id"],
                    Animal=x["species"].title(),
                    Classification=x["level"],
                    Risk=f"{x['p_dangerous']:.0%}" if x["p_dangerous"] is not None else "N/A",
                    Priority=x["vet_priority"] or x["draft_priority"],
                    Status="Confirmed" if x["vet_priority"] else "Pending Vet",
                    Symptoms=", ".join(x["symptoms"]),
                )
                for x in cs
            ])
            st.dataframe(df_cases.sort_values("Priority", key=lambda s: s.map(order)), hide_index=True, use_container_width=True)

            st.divider()
            cid = st.selectbox("Select Case to Confirm", list(B.CASES))
            c = B.CASES[cid]
            opts = ["Critical", "High", "Medium", "Low"]
            pri = st.selectbox(
                "Confirmed Clinical Priority",
                opts,
                index=opts.index(c["vet_priority"] or (c["draft_priority"] if c["draft_priority"] in opts else "Medium")),
            )
            vet_name = st.text_input("Veterinarian Name")
            notes = st.text_area("Clinical Notes", value=c["vet_notes"])
            if st.button("Save Vet Review", type="primary"):
                st.success(B.vet_review(cid, pri, notes, vet_name or "vet"))

    with t3:
        if B.AUDIT:
            d = pd.DataFrame(B.AUDIT)
            st.dataframe(d, hide_index=True, use_container_width=True)
            st.download_button("Download Audit CSV", d.to_csv(index=False), "vetcare_audit.csv", "text/csv")
        else:
            st.info("No audit events logged yet.")

