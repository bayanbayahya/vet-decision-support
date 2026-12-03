import pandas as pd
import streamlit as st
from streamlit_geolocation import streamlit_geolocation
import backend as B

st.set_page_config(page_title="VetCare Jeddah — Animal Condition Classifier", page_icon="🐾", layout="centered")
st.markdown("""<style>
.block-container{max-width:920px;padding-top:1rem}
.hero{text-align:center;padding:1.45rem 1.2rem;background:linear-gradient(135deg,#0f172a,#1d4ed8);color:#fff;border-radius:16px;margin-bottom:1.1rem;box-shadow:0 4px 14px rgba(29,78,216,0.18)}
.hero h1{color:#fff;margin:.2rem 0;font-size:1.9rem;font-weight:800} .hero p{margin:0;opacity:.92;font-size:1rem}
.big{border-radius:14px;padding:1.15rem 1.35rem;margin:.7rem 0;border-left:10px solid var(--c);background:var(--b)}
.big .t{font-size:1.55rem;font-weight:800;color:var(--c)} .big .s{font-size:1rem;color:#1e293b;margin-top:.3rem}
.clinic-card{background:#f8fafc;border:1px solid #e2e8f0;border-left:5px solid #2563eb;border-radius:12px;padding:0.95rem 1.15rem;margin-bottom:0.75rem}
.track-card{background:#fef2f2;border:1.5px solid #fca5a5;border-left:6px solid #dc2626;border-radius:12px;padding:1rem 1.2rem;margin:0.8rem 0}
.profile-banner{background:#eff6ff;border:1px solid #bfdbfe;border-left:5px solid #1d4ed8;border-radius:10px;padding:0.75rem 1rem;margin-bottom:0.8rem}
.chip{display:inline-block;background:#e0e7ff;color:#1e3a8a;padding:3px 10px;border-radius:999px;font-size:0.85rem;font-weight:600;margin:2px 4px 2px 0}
.stButton>button{border-radius:10px;font-weight:600}
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("page", "home")
ss.setdefault("case", None)
ss.setdefault("gps_lat", None)
ss.setdefault("gps_lon", None)
ss.setdefault("gps_acc", None)
ss.setdefault("profile", None)

def go(p):
    ss.page = p

LEVEL = {
    "EMERGENCY": ("#b91c1c", "#fef2f2", "🚨 CRITICAL / EMERGENCY CONDITION", "Immediate veterinary care or ambulance dispatch in Jeddah is recommended."),
    "POSSIBLY NOT AN EMERGENCY": ("#15803d", "#f0fdf4", "✅ NON-EMERGENCY CONDITION", "Low predicted risk. Monitor closely and visit a clinic if signs worsen."),
    "UNAVAILABLE": ("#475569", "#f1f5f9", "❓ NO SYMPTOMS SELECTED", "Please select at least one symptom to classify the condition."),
}

st.markdown(
    "<div class='hero'><div style='font-size:2.1rem'>🐾</div>"
    "<h1>VetCare Jeddah — Animal Condition Classifier</h1>"
    "<p>Machine Learning Symptom Triage & Nearest Veterinary Clinic Routing</p></div>",
    unsafe_allow_html=True,
)

nav_items = [
    ("home", "🏠 Home"),
    ("report", "🚨 Classify"),
    ("profile", "🐾 Pet Profile"),
    ("clinics", "🏥 Clinics"),
    ("feedback", "💬 Feedback"),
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

def render_ambulance_tracking(r):
    u = r["dispatch_unit"]
    st.markdown(f"""
    <div class='track-card'>
        <div style='display:flex;justify-content:space-between;align-items:center;'>
            <strong style='font-size:1.15rem;color:#991b1b;'>🚑 Live Ambulance Tracking — {u['unit_id']}</strong>
            <span style='background:#dc2626;color:#fff;padding:3px 10px;border-radius:999px;font-size:0.85rem;font-weight:700;'>{r['dispatch_status']}</span>
        </div>
        <div style='color:#1e293b;font-size:0.95rem;margin-top:6px;'>
            👤 <strong>Driver:</strong> {u['driver']} · 📞 <strong>Phone:</strong> {u['phone']}<br>
            📍 <strong>Dispatch Base:</strong> {u['base']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Status", r["dispatch_status"])
    m2.metric("Remaining Distance", f"{u['remaining_km']} km")
    m3.metric("Estimated Arrival (ETA)", f"{u['eta_min']} min" if u["eta_min"] > 0 else "Arrived")

    st.progress(float(r.get("dispatch_progress", 0.2)), text=f"Ambulance Route Progress ({int(r.get('dispatch_progress', 0.2)*100)}%)")

    stages = ["Dispatching", "En Route", "Arrived"]
    cur_idx = stages.index(r["dispatch_status"]) if r["dispatch_status"] in stages else 0
    c_stage, c_btn = st.columns([2, 1])
    with c_stage:
        next_stage = st.selectbox("Update Live Dispatch Stage", stages, index=cur_idx, key=f"stage_{r['case_id']}")
    with c_btn:
        st.write("")
        st.write("")
        if st.button("Refresh Tracking", key=f"upd_{r['case_id']}", use_container_width=True):
            B.update_ambulance_stage(r["case_id"], next_stage)
            st.rerun()

    track_pts = [
        {"lat": r["lat"], "lon": r["lon"]},
        {"lat": u["curr_lat"], "lon": u["curr_lon"]},
    ]
    st.caption(f"🗺️ Live Map: Patient Location (`{r['lat']:.4f}, {r['lon']:.4f}`) & Ambulance {u['unit_id']} (`{u['curr_lat']:.4f}, {u['curr_lon']:.4f}`)")
    st.map(pd.DataFrame(track_pts), zoom=12)

    nav_url = B.google_maps_url(r["lat"], r["lon"], u["curr_lat"], u["curr_lon"])
    st.link_button("🧭 Open Live Ambulance Route in Google Maps", nav_url, use_container_width=True)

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
    m3.metric("Selected Symptoms", len(r["symptoms"]))

    if r["p_dangerous"] is not None:
        st.progress(min(max(float(r["p_dangerous"]), 0.0), 1.0), text=f"Random Forest Emergency Probability: {r['p_dangerous']:.1%}")

    st.write(B.explain(r))

    if r["drivers"]:
        chips = "".join(f"<span class='chip'>{s}</span>" for s in r["drivers"])
        st.markdown(f"**Model Feature Drivers:** {chips}", unsafe_allow_html=True)

    for reason in r["urgent_reasons"]:
        st.error(f"⚠️ {reason}")

    # Critical / Emergency Case -> Call an Ambulance -> Live Ambulance Tracking
    if r["level"] == "EMERGENCY":
        st.divider()
        if not r.get("ambulance_called"):
            st.warning("🚨 **Critical / Emergency Case Detected** — Dispatch the nearest Jeddah veterinary ambulance immediately.")
            if st.button("🚑 Call an Ambulance", key=f"call_amb_{r['case_id']}", type="primary", use_container_width=True):
                B.call_ambulance(r["case_id"])
                st.rerun()
        else:
            render_ambulance_tracking(r)
        st.divider()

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

    # Inline Feedback Section for Closed-Loop Improvement
    st.divider()
    with st.expander("💬 Rate This Triage & Help Enhance the App"):
        with st.form(f"quick_fb_{r['case_id']}"):
            f1, f2 = st.columns(2)
            with f1:
                outcome = st.selectbox("Triage Result Accuracy", ["Accurate & Helpful", "Urgency Too High", "Urgency Too Low"])
            with f2:
                rating = st.slider("Experience Rating (1–5)", 1, 5, 5)
            note = st.text_input("Suggestions to improve classification or ambulance routing (optional)")
            if st.form_submit_button("Submit Feedback", use_container_width=True):
                B.submit_feedback(rating, "Case Triage", outcome, note, case_id=r["case_id"])
                st.success("✅ Thank you! Your feedback has been logged to improve the system.")

# ---------- PAGE 1: HOME ----------
if ss.page == "home":
    st.markdown("### Instant AI Triage & Veterinary Decision Support")
    st.write(
        "Select an animal's species and observed symptoms to classify whether the condition is a **Critical / Emergency** "
        "or **Non-Emergency** case, call a Jeddah emergency ambulance if critical, and view the nearest veterinary clinics."
    )
    st.button("🚨  CLASSIFY ANIMAL CONDITION NOW", on_click=go, args=("report",), type="primary", use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.button("🐾 Owner & Pet Profile", on_click=go, args=("profile",), use_container_width=True)
    c2.button("🏥 Jeddah Clinics", on_click=go, args=("clinics",), use_container_width=True)
    c3.button("💬 App Feedback", on_click=go, args=("feedback",), use_container_width=True)

    st.divider()
    col_a, col_b, col_c = st.columns(3)
    col_a.info("**1. Hybrid Triage**\nCombines red-flag clinical rules with a 300-tree Random Forest model.")
    col_b.info("**2. Ambulance Dispatch**\nOne-click ambulance dispatch and live tracking for critical cases.")
    col_c.info("**3. Closed-Loop Learning**\nPet profiles, vet review, and owner feedback enhance accuracy.")

    if ss.case in B.CASES:
        st.divider()
        st.subheader("Latest Classified Case")
        result_view(B.CASES[ss.case])

    st.caption("Research prototype — decision support only; a licensed veterinarian makes the final clinical decision.")

# ---------- PAGE 2: CLASSIFY CASE ----------
elif ss.page == "report":
    st.header("🚨 Classify Animal Condition")
    prev = B.CASES.get(ss.case)
    prof = ss.profile

    if prof:
        p_col1, p_col2 = st.columns([3, 1])
        with p_col1:
            st.markdown(
                f"<div class='profile-banner'>🐾 <strong>Saved Pet Profile Active:</strong> "
                f"{prof['pet_name'] or 'Pet'} ({prof['species'].title()}, {prof['age']}) · "
                f"Owner: {prof['owner_name'] or 'N/A'} ({prof['area']})</div>",
                unsafe_allow_html=True,
            )
        with p_col2:
            st.button("Edit Profile", on_click=go, args=("profile",), use_container_width=True)

    gps_widget("report")

    default_species = (
        prev["species"] if prev else (prof["species"] if prof else "dog")
    )
    default_age = (
        prev["age"] if prev else (prof["age"] if prof else "adult")
    )
    default_area = (
        prev["area"] if prev and prev["area"] in B.AREAS
        else (prof["area"] if prof and prof["area"] in B.AREAS else B.AREAS[0])
    )
    default_phone = (
        prev["phone_kept_local"] if prev else (prof["phone"] if prof else "")
    )
    age_opts = ["young", "adult", "old"]

    with st.form("classify_form"):
        c1, c2 = st.columns(2)
        with c1:
            species = st.selectbox(
                "Animal Species",
                B.SPECIES,
                index=B.SPECIES.index(default_species) if default_species in B.SPECIES else B.SPECIES.index("dog"),
            )
            age = st.selectbox("Age Group", age_opts, index=age_opts.index(default_age) if default_age in age_opts else 1)
        with c2:
            area = st.selectbox(
                "Jeddah District (if GPS is off)",
                B.AREAS,
                index=B.AREAS.index(default_area),
            )
            temp = st.number_input("Body Temperature in °F (0 = unknown)", 0.0, 115.0, 0.0, step=0.1)

        picked = st.multiselect("Select Symptoms", sorted(B.keep))

        with st.expander("Optional Owner Contact"):
            phone = st.text_input("Owner Phone (kept in session memory only)", value=default_phone)

        ok = st.form_submit_button("🔍 Classify Condition", type="primary", use_container_width=True)

    if ok:
        r = B.assess(
            species,
            picked,
            temp or None,
            age,
            area,
            phone,
            pet_name=prof["pet_name"] if prof else "",
            owner_name=prof["owner_name"] if prof else "",
            case_id=prev["case_id"] if prev else None,
            lat=ss.gps_lat,
            lon=ss.gps_lon,
        )
        ss.case = r["case_id"]

    if ss.case in B.CASES:
        result_view(B.CASES[ss.case])
        st.button("🔄 Start New Classification", on_click=lambda: ss.update(case=None))

# ---------- PAGE 3: OWNER & PET PROFILE ----------
elif ss.page == "profile":
    st.header("🐾 Owner & Pet Profile")
    st.write("Save your owner and pet details in session memory to auto-fill emergency classifications faster.")

    prof = ss.profile or {}
    age_opts = ["young", "adult", "old"]

    with st.form("profile_form"):
        st.subheader("Owner Information")
        o1, o2 = st.columns(2)
        with o1:
            owner_name = st.text_input("Owner Name", value=prof.get("owner_name", ""))
            phone = st.text_input("Phone Number", value=prof.get("phone", ""), placeholder="+966 5X XXX XXXX")
        with o2:
            area = st.selectbox(
                "Default Jeddah District",
                B.AREAS,
                index=B.AREAS.index(prof["area"]) if prof.get("area") in B.AREAS else 0,
            )

        st.subheader("Pet Information")
        p1, p2, p3 = st.columns(3)
        with p1:
            pet_name = st.text_input("Pet Name", value=prof.get("pet_name", ""))
        with p2:
            cur_sp = prof.get("species", "dog")
            species = st.selectbox(
                "Species",
                B.SPECIES,
                index=B.SPECIES.index(cur_sp) if cur_sp in B.SPECIES else B.SPECIES.index("dog"),
            )
        with p3:
            cur_age = prof.get("age", "adult")
            age = st.selectbox("Age Group", age_opts, index=age_opts.index(cur_age) if cur_age in age_opts else 1)

        notes = st.text_area("Medical Notes / Allergies (optional)", value=prof.get("notes", ""))

        s1, s2 = st.columns(2)
        save_btn = s1.form_submit_button("💾 Save Profile", type="primary", use_container_width=True)
        clear_btn = s2.form_submit_button("🗑️ Clear Profile", use_container_width=True)

    if save_btn:
        ss.profile = {
            "owner_name": owner_name.strip(),
            "phone": phone.strip(),
            "area": area,
            "pet_name": pet_name.strip(),
            "species": species,
            "age": age,
            "notes": notes.strip(),
        }
        B.log("PROFILE", "profile_saved", pet=pet_name.strip() or species, species=species, area=area)
        st.success("✅ Owner & Pet Profile saved! It will automatically pre-fill **Classify**.")

    if clear_btn:
        ss.profile = None
        st.info("Profile cleared.")

    if ss.profile:
        st.divider()
        st.subheader("Active Profile Summary")
        p = ss.profile
        c1, c2, c3 = st.columns(3)
        c1.metric("Pet", f"{p['pet_name'] or 'Unnamed'} ({p['species'].title()})")
        c2.metric("Owner", p["owner_name"] or "Not set")
        c3.metric("District", p["area"].split("(")[0].strip())
        if p.get("notes"):
            st.info(f"**Medical Notes:** {p['notes']}")
        st.button("🚨 Classify Symptoms for This Pet", on_click=go, args=("report",), type="primary", use_container_width=True)

# ---------- PAGE 4: JEDDAH CLINICS ----------
elif ss.page == "clinics":
    st.header("🏥 Veterinary Clinics in Jeddah")
    gps_widget("clinics")

    prof = ss.profile or {}
    c1, c2, c3 = st.columns([1.2, 1.5, 1])
    with c1:
        cur_sp = prof.get("species", "dog")
        sp = st.selectbox("Animal Species", B.SPECIES, index=B.SPECIES.index(cur_sp) if cur_sp in B.SPECIES else B.SPECIES.index("dog"))
    with c2:
        cur_ar = prof.get("area", B.AREAS[0])
        ar = st.selectbox("Jeddah District", B.AREAS, index=B.AREAS.index(cur_ar) if cur_ar in B.AREAS else 0)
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

# ---------- PAGE 5: SYSTEM FEEDBACK ----------
elif ss.page == "feedback":
    st.header("💬 System & Triage Feedback")
    st.write("Share feedback on classification accuracy, ambulance tracking, or app usability to help improve VetCare Jeddah.")

    case_ids = ["General"] + list(B.CASES.keys())
    default_cid_idx = case_ids.index(ss.case) if ss.case in case_ids else 0

    with st.form("feedback_form"):
        f1, f2 = st.columns(2)
        with f1:
            category = st.selectbox(
                "Feedback Area",
                ["Classification Accuracy", "Ambulance Dispatch & Tracking", "Jeddah Clinics & GPS", "App Design / New Feature"],
            )
            outcome = st.selectbox(
                "Evaluation",
                ["Accurate & Helpful", "Urgency Too High", "Urgency Too Low", "Feature Suggestion"],
            )
        with f2:
            rating = st.slider("Overall Rating (1 = Poor, 5 = Excellent)", 1, 5, 5)
            linked_case = st.selectbox("Related Case ID (optional)", case_ids, index=default_cid_idx)

        comment = st.text_area("Your Feedback / Improvement Suggestions", placeholder="Tell us what worked well or what should be improved...")
        submitted = st.form_submit_button("📩 Submit Feedback", type="primary", use_container_width=True)

    if submitted:
        fb = B.submit_feedback(
            rating=rating,
            category=category,
            outcome=outcome,
            comment=comment,
            case_id=None if linked_case == "General" else linked_case,
        )
        st.success(f"✅ Feedback recorded (`{fb['feedback_id']}`). Thank you for helping enhance the system!")

    if B.FEEDBACK:
        st.divider()
        st.subheader("Submitted Feedback Summary")
        df_fb = pd.DataFrame(B.FEEDBACK)
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Responses", len(df_fb))
        m2.metric("Average Rating", f"{df_fb['rating'].mean():.1f} / 5")
        acc_rate = (df_fb["outcome"] == "Accurate & Helpful").mean() * 100
        m3.metric("Helpful / Accurate", f"{acc_rate:.0f}%")
        st.dataframe(df_fb, hide_index=True, use_container_width=True)

# ---------- PAGE 6: MODEL & VET REVIEW ----------
else:
    st.header("📊 ML Model Insights & Vet Review")
    t1, t2, t3 = st.tabs(["🧠 ML Model & Dataset", "🩺 Vet Case Review", "📜 Audit & Feedback Log"])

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
            st.info("No cases classified in this session yet. Use **Classify** to test the model.")
        else:
            df_cases = pd.DataFrame([
                dict(
                    Case=x["case_id"],
                    Pet=x.get("pet_name") or "-",
                    Animal=x["species"].title(),
                    Classification=x["level"],
                    Ambulance=f"{x['dispatch_unit']['unit_id']} ({x['dispatch_status']})" if x.get("ambulance_called") else "Not Requested",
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
        if B.FEEDBACK:
            st.subheader("User Feedback Log")
            df_f = pd.DataFrame(B.FEEDBACK)
            st.dataframe(df_f, hide_index=True, use_container_width=True)
            st.download_button("Download Feedback CSV", df_f.to_csv(index=False), "vetcare_feedback.csv", "text/csv")

        st.subheader("System Audit Log")
        if B.AUDIT:
            d = pd.DataFrame(B.AUDIT)
            st.dataframe(d, hide_index=True, use_container_width=True)
            st.download_button("Download Audit CSV", d.to_csv(index=False), "vetcare_audit.csv", "text/csv")
        else:
            st.info("No audit events logged yet.")


