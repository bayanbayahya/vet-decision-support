import pandas as pd
import streamlit as st
from streamlit_geolocation import streamlit_geolocation
import backend as B

st.set_page_config(page_title="VetCare Jeddah - Emergency & Rescue", page_icon="🐾", layout="centered")
st.markdown("""<style>
.block-container{max-width:920px;padding-top:1rem}
.hero{text-align:center;padding:1.5rem 1rem;background:linear-gradient(135deg,#1e3a8a,#3b82f6);color:#fff;border-radius:14px;margin-bottom:1.1rem}
.hero h1{color:#fff;margin:.2rem 0;font-size:1.95rem} .hero p{margin:0;opacity:.95}
.big{border-radius:12px;padding:1.1rem 1.3rem;margin:.6rem 0;border-left:12px solid var(--c);background:var(--b)}
.big .t{font-size:1.6rem;font-weight:800;color:var(--c)} .big .s{font-size:1.02rem;color:#222;margin-top:.3rem}
.clinic-card{background:#f8fafc;border:1px solid #e2e8f0;border-left:5px solid #2563eb;border-radius:10px;padding:0.9rem 1.1rem;margin-bottom:0.7rem}
.unit-card{background:#eff6ff;border:1px solid #bfdbfe;border-left:5px solid #1d4ed8;border-radius:10px;padding:0.9rem 1.1rem;margin:0.6rem 0}
.stButton>button{border-radius:10px;font-weight:600}
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("page", "home")
ss.setdefault("case", None)
ss.setdefault("gps_lat", None)
ss.setdefault("gps_lon", None)
ss.setdefault("gps_acc", None)
ss.setdefault("amb_gps_lat", None)
ss.setdefault("amb_gps_lon", None)

def go(p):
    ss.page = p

EMERG = {
    "Not sure / mild signs": "",
    "Difficulty breathing": "struggling to breathe",
    "Seizure / fits": "had a seizure",
    "Heavy bleeding": "heavy bleeding",
    "Collapsed / cannot stand": "collapsed cannot stand",
    "Poisoning": "possible poison",
    "Vomiting or diarrhea": "vomiting and diarrhea",
    "Skin itching / rash": "itching scratching skin rashes",
    "Eye problem": "watery eye eye discharge",
    "Not eating / tired": "loss of appetite tiredness",
}

LEVEL = {
    "EMERGENCY": ("#c62828", "#fdecea", "🚨 This looks like an EMERGENCY", "Please contact a Jeddah veterinarian or rescue unit immediately."),
    "POSSIBLY NOT AN EMERGENCY": ("#2e7d32", "#e8f5e9", "✅ Probably not an emergency", "Keep watching the animal. If it gets worse, treat it as an emergency."),
    "UNAVAILABLE": ("#546e7a", "#eceff1", "❓ We could not tell", "Not enough information. Please add details or call a vet."),
}

st.markdown(
    "<div class='hero'><div style='font-size:2.1rem'>🐾</div>"
    "<h1>VetCare Jeddah — Emergency & Stray Rescue</h1>"
    "<p>ML Symptom Triage, Live GPS Routing & Ambulance Dispatch in Jeddah</p></div>",
    unsafe_allow_html=True,
)

nav_items = [
    ("home", "🏠 Home"),
    ("report", "🚨 Emergency"),
    ("stray", "🐕 Stray Rescue"),
    ("track", "🚑 Track Dispatch"),
    ("clinics", "🏥 Clinics"),
    ("vet", "🩺 Vet Area"),
]
nav = st.columns(len(nav_items))
for c, (k, label) in zip(nav, nav_items):
    c.button(label, on_click=go, args=(k,), use_container_width=True, type="primary" if ss.page == k else "secondary")
st.divider()

def gps_widget(key_suffix=""):
    col1, col2 = st.columns([1, 2.2])
    with col1:
        st.caption("📡 Detect Live GPS")
        loc = streamlit_geolocation()
    with col2:
        if loc and loc.get("latitude") is not None and loc.get("longitude") is not None:
            ss.gps_lat = float(loc["latitude"])
            ss.gps_lon = float(loc["longitude"])
            ss.gps_acc = loc.get("accuracy")
        if ss.gps_lat is not None and ss.gps_lon is not None:
            acc_txt = f" (±{int(ss.gps_acc)}m)" if ss.gps_acc else ""
            st.success(f"📍 **Live GPS Connected:** `{ss.gps_lat:.5f}, {ss.gps_lon:.5f}`{acc_txt}")
            if st.button("Clear GPS (Use District Fallback)", key=f"clear_gps_{key_suffix}"):
                ss.gps_lat = None
                ss.gps_lon = None
                ss.gps_acc = None
                st.rerun()
        else:
            st.info("Click the GPS target icon on the left to use live coordinates, or select a Jeddah district below.")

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
    st.link_button(f"🗺️ Navigate to {c['name']} (Google Maps)", c["maps_url"], use_container_width=True)

def render_map(points, zoom=11):
    st.map(pd.DataFrame(points), zoom=zoom)

def result_view(r):
    col, bg, title, sub = LEVEL[r["level"]]
    st.markdown(f"<div class='big' style='--c:{col};--b:{bg}'><div class='t'>{title}</div><div class='s'>{sub}</div></div>", unsafe_allow_html=True)
    st.write(B.explain(r))

    u = r["dispatch_unit"]
    st.markdown(f"""
    <div class='unit-card'>
        <strong>🚑 Assigned Jeddah Rescue Unit: {u['unit_id']}</strong> ({r['dispatch_status']})<br>
        👤 Driver: {u['driver']} · 📞 {u['phone']}<br>
        📍 Base: {u['base']} · 🚗 Distance: <strong>{u['remaining_km']} km</strong> · ⏱️ Est. Arrival: <strong>{u['eta_min']} min</strong>
    </div>
    """, unsafe_allow_html=True)
    if st.button("📍 Open Live Ambulance Dispatch Tracker", key=f"open_track_{r['case_id']}", use_container_width=True):
        go("track")
        st.rerun()

    g = r["guidance"]
    st.subheader("What to do now")
    if g:
        st.info(f"**{g['topic']}** — {g['text']}")
    else:
        st.warning("Please contact a veterinary professional.")

    if r["clinics"]:
        st.subheader(f"Nearest clinics in Jeddah (from {r['location_label']})")
        for c in r["clinics"][:3]:
            render_clinic_card(c)
        pts = [{"lat": r["lat"], "lon": r["lon"]}] + [{"lat": c["lat"], "lon": c["lon"]} for c in r["clinics"][:3]]
        render_map(pts, zoom=11)

    with st.expander("More details"):
        st.write(f"Case number: **{r['case_id']}** ({r.get('case_type', 'Case')}, v{r['version']})")
        st.write(f"Location source: **{r['location_label']}**")
        st.write(f"Priority (provisional, vet confirms): **{r['vet_priority'] or r['draft_priority']}**")
        if r["p_dangerous"] is not None:
            st.write(f"Estimated ML risk: {r['p_dangerous']:.0%}")
        for x in r["urgent_reasons"]:
            st.error(x)
        st.write("Follow-up questions: " + " · ".join(r["questions"]))

    if r.get("case_type") == "Owner Emergency":
        st.button("Add more information to this case", on_click=go, args=("report",))

# ---------- PAGE 1: HOME ----------
if ss.page == "home":
    st.markdown("### Need immediate veterinary help or found an injured stray in Jeddah?")
    b1, b2 = st.columns(2)
    b1.button("🚨  REPORT PET EMERGENCY", on_click=go, args=("report",), type="primary", use_container_width=True)
    b2.button("🐕  REPORT STRAY ANIMAL", on_click=go, args=("stray",), type="primary", use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.button("🚑 Track Dispatch", on_click=go, args=("track",), use_container_width=True)
    c2.button("🏥 Jeddah Clinics", on_click=go, args=("clinics",), use_container_width=True)
    c3.button("🩺 Vet Area", on_click=go, args=("vet",), use_container_width=True)

    st.markdown(
        "**System Architecture (CSV ML + Jeddah GPS)**\n"
        "1. **Symptom Triage:** Safety rules + Random Forest trained on `animal_condition_merged.csv`\n"
        "2. **Stray Rescue Reporting:** Citizen GPS pinpointing for injured, trapped, or sick strays in Jeddah\n"
        "3. **Live Dispatch Tracker:** Nearest Jeddah rescue unit assignment, live distance/ETA, and Google Maps routing\n"
        "4. **Clinician Review:** Veterinarian priority confirmation and CSV audit log export"
    )
    if ss.case in B.CASES:
        st.divider()
        st.subheader("Active / Last Case")
        result_view(B.CASES[ss.case])
    st.caption("Research prototype — decision support only; a veterinarian makes the final decision.")

# ---------- PAGE 2: REPORT OWNER EMERGENCY ----------
elif ss.page == "report":
    st.header("🚨 Report a Pet Emergency")
    prev = B.CASES.get(ss.case) if (ss.case and B.CASES.get(ss.case, {}).get("case_type") == "Owner Emergency") else None

    st.subheader("📍 Step 1: Your Location in Jeddah")
    gps_widget("report")

    with st.form("f"):
        species = st.selectbox(
            "1. What animal is it?",
            B.SPECIES,
            index=B.SPECIES.index(prev["species"]) if prev else B.SPECIES.index("dog"),
        )
        kind = st.selectbox("2. What is happening?", list(EMERG))
        text = st.text_area("3. Tell us more in your own words (optional)", placeholder="e.g. he is throwing up and will not eat")
        area = st.selectbox(
            "4. Jeddah District (fallback if GPS is off)",
            B.AREAS,
            index=B.AREAS.index(prev["area"]) if prev and prev["area"] in B.AREAS else 0,
        )
        with st.expander("Extra details (optional)"):
            temp = st.number_input("Temperature in °F (0 = unknown)", 0.0, 115.0, 0.0, step=0.1)
            age = st.selectbox("Age", ["young", "adult", "old"], index=1)
            picked = st.multiselect("Pick symptoms from the list", sorted(B.keep))
            phone = st.text_input("Phone number (kept in session memory only)")
        ok = st.form_submit_button("Check now", type="primary", use_container_width=True)

    if ok:
        try:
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
        except Exception as ex:
            st.error(f"We could not complete the check ({ex}). Please contact a veterinarian directly.")

    if ss.case in B.CASES:
        result_view(B.CASES[ss.case])
    if ss.case:
        st.button("Start a new case", on_click=lambda: ss.update(case=None))

# ---------- PAGE 3: REPORT STRAY ANIMAL ----------
elif ss.page == "stray":
    st.header("🐕 Report a Stray Animal in Jeddah")
    st.write("Pinpoint an injured, trapped, or sick stray animal in Jeddah to alert the nearest rescue unit and clinic.")

    st.subheader("📍 Step 1: Stray Animal Location")
    gps_widget("stray")

    with st.form("stray_form"):
        c1, c2 = st.columns(2)
        with c1:
            sp = st.selectbox("Animal Type", B.SPECIES, index=B.SPECIES.index("cat"))
            cond = st.selectbox("Animal Condition", list(B.STRAY_CONDITIONS.keys()))
            area = st.selectbox("Jeddah District (fallback if GPS is off)", B.AREAS)
        with c2:
            desc = st.text_area("Situation & Landmarks", placeholder="e.g. injured cat near Al Baik on Sari Street, unable to walk", height=115)
            rep_name = st.text_input("Your Name (optional)")
            rep_phone = st.text_input("Your Phone (optional)", placeholder="+966 5X XXX XXXX")
        urgent_flag = st.checkbox("⚠️ Immediate danger (on a busy road, heavy bleeding, or unconscious)")
        sub = st.form_submit_button("🚑 Submit Stray Rescue Report", type="primary", use_container_width=True)

    if sub:
        r = B.report_stray(
            sp, cond, desc, area,
            reporter_name=rep_name, reporter_phone=rep_phone,
            urgent_flag=urgent_flag, lat=ss.gps_lat, lon=ss.gps_lon,
        )
        ss.case = r["case_id"]
        st.success(f"Rescue report **{r['case_id']}** logged! Nearest unit **{r['dispatch_unit']['unit_id']}** assigned.")

    if ss.case in B.CASES and B.CASES[ss.case].get("case_type") == "Stray Rescue":
        result_view(B.CASES[ss.case])

    strays = [x for x in B.CASES.values() if x.get("case_type") == "Stray Rescue"]
    if strays:
        st.divider()
        st.subheader(f"📋 Active Stray Rescue Reports ({len(strays)})")
        for s_rec in reversed(strays):
            st.write(
                f"**{s_rec['case_id']}** · {s_rec['species'].title()} ({s_rec['condition']}) · "
                f"📍 {s_rec['location_label']} · Unit **{s_rec['dispatch_unit']['unit_id']}** [{s_rec['dispatch_status']}]"
            )

# ---------- PAGE 4: TRACK AMBULANCE & DISPATCH ----------
elif ss.page == "track":
    st.header("🚑 Track Jeddah Ambulance & Dispatch")
    all_cases = list(B.CASES.values())
    if not all_cases:
        st.info("No active emergency or stray cases yet. Submit a case in **Emergency** or **Stray Rescue** to track dispatch live.")
    else:
        case_ids = [c["case_id"] for c in reversed(all_cases)]
        default_idx = case_ids.index(ss.case) if ss.case in case_ids else 0
        sel_id = st.selectbox(
            "Select Case to Track",
            case_ids,
            index=default_idx,
            format_func=lambda cid: f"{cid} — {B.CASES[cid]['species'].title()} ({B.CASES[cid].get('case_type', 'Case')}) [{B.CASES[cid]['dispatch_status']}]",
        )
        rec = B.CASES[sel_id]
        u = rec["dispatch_unit"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Unit", u["unit_id"])
        m2.metric("Status", rec["dispatch_status"])
        m3.metric("Distance", f"{u['remaining_km']} km")
        m4.metric("Est. ETA", f"{u['eta_min']} min")

        st.progress(float(rec.get("dispatch_progress", 0.2)))
        st.write(f"**Patient / Case:** {rec['species'].title()} · Priority: **{rec['vet_priority'] or rec['draft_priority']}** · Location: **{rec['location_label']}**")
        st.write(f"**Driver:** {u['driver']} · 📞 {u['phone']} · Base: {u['base']}")

        st.subheader("📡 Update Dispatch Status / Live Ambulance GPS")
        c_stat, c_gps = st.columns([1.4, 1])
        with c_stat:
            statuses = ["Standby", "Dispatching", "En Route", "Arrived", "Completed"]
            cur_idx = statuses.index(rec["dispatch_status"]) if rec["dispatch_status"] in statuses else 1
            new_st = st.selectbox("Dispatch Stage", statuses, index=cur_idx, key=f"st_{sel_id}")
            if st.button("Update Stage & Recalculate ETA", key=f"btn_st_{sel_id}", use_container_width=True):
                B.update_dispatch_status(sel_id, new_st, live_amb_lat=ss.amb_gps_lat, live_amb_lon=ss.amb_gps_lon)
                st.rerun()
        with c_gps:
            st.caption("Driver Live GPS (optional)")
            amb_loc = streamlit_geolocation()
            if amb_loc and amb_loc.get("latitude") is not None:
                ss.amb_gps_lat = float(amb_loc["latitude"])
                ss.amb_gps_lon = float(amb_loc["longitude"])
                B.update_dispatch_status(sel_id, rec["dispatch_status"], live_amb_lat=ss.amb_gps_lat, live_amb_lon=ss.amb_gps_lon)
                st.success(f"Driver GPS synced: {ss.amb_gps_lat:.5f}, {ss.amb_gps_lon:.5f}")

        st.subheader("🗺️ Live Jeddah Dispatch Map (Incident + Ambulance + Nearest Clinic)")
        map_pts = [
            {"lat": rec["lat"], "lon": rec["lon"]},
            {"lat": u["curr_lat"], "lon": u["curr_lon"]},
        ]
        if rec["clinics"]:
            map_pts.append({"lat": rec["clinics"][0]["lat"], "lon": rec["clinics"][0]["lon"]})
        render_map(map_pts, zoom=12)

        nav_url = B.google_maps_url(rec["lat"], rec["lon"], u["curr_lat"], u["curr_lon"])
        st.link_button("🧭 Open Driver Route to Incident in Google Maps", nav_url, use_container_width=True)

# ---------- PAGE 5: JEDDAH CLINICS ----------
elif ss.page == "clinics":
    st.header("🏥 Veterinary Clinics in Jeddah")
    gps_widget("clinics")

    c1, c2, c3 = st.columns([1.2, 1.5, 1])
    with c1:
        sp = st.selectbox("Animal", B.SPECIES, index=B.SPECIES.index("dog"))
    with c2:
        ar = st.selectbox("Jeddah District (fallback)", B.AREAS)
    with c3:
        emerg_only = st.checkbox("24/7 Emergency only", value=False)

    u_lat, u_lon, loc_label = B.resolve_coordinates(ar, ss.gps_lat, ss.gps_lon)
    st.caption(f"Sorted by distance from: **{loc_label}**")

    rows = B.find_clinics(sp, area=ar, lat=ss.gps_lat, lon=ss.gps_lon, emergency_only=emerg_only)
    if rows:
        pts = [{"lat": u_lat, "lon": u_lon}] + [{"lat": c["lat"], "lon": c["lon"]} for c in rows]
        render_map(pts, zoom=11)
        for c in rows:
            render_clinic_card(c)
    else:
        st.info("No suitable clinic found. Please call a veterinarian directly.")

# ---------- PAGE 6: VET AREA ----------
else:
    st.header("🩺 Vet & Dispatch Area")
    t1, t2, t3 = st.tabs(["Active cases", "Review a case", "Audit log (CSV)"])
    cs = list(B.CASES.values())
    order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3, "Unknown": 4}
    with t1:
        a, b, c = st.columns(3)
        a.metric("Total Cases", len(cs))
        b.metric("Emergencies", sum(x["level"] == "EMERGENCY" for x in cs))
        c.metric("Awaiting Vet Review", sum(not x["vet_priority"] for x in cs))
        if cs:
            df = pd.DataFrame([
                dict(
                    Case=x["case_id"],
                    Type=x.get("case_type", "Emergency"),
                    Animal=x["species"],
                    Location=x["location_label"],
                    Unit=f"{x['dispatch_unit']['unit_id']} ({x['dispatch_status']})",
                    Priority=x["vet_priority"] or x["draft_priority"],
                    Status="Reviewed" if x["vet_priority"] else "Waiting",
                    Symptoms=", ".join(x["symptoms"]),
                )
                for x in cs
            ])
            st.dataframe(df.sort_values("Priority", key=lambda s: s.map(order)), hide_index=True, use_container_width=True)
        else:
            st.info("No cases yet.")
    with t2:
        if not cs:
            st.info("No cases yet.")
        else:
            cid = st.selectbox("Case", list(B.CASES))
            c = B.CASES[cid]
            st.write(f"**{c['species']}** ({c.get('case_type', 'Emergency')}) · {c['location_label']} · {', '.join(c['symptoms']) or 'no recognised symptoms'} · draft priority: {c['draft_priority']}")
            opts = ["Critical", "High", "Medium", "Low"]
            pri = st.selectbox("Confirmed priority", opts, index=opts.index(c["vet_priority"] or (c["draft_priority"] if c["draft_priority"] in opts else "Medium")))
            name = st.text_input("Vet name")
            notes = st.text_area("Notes", value=c["vet_notes"])
            if st.button("Save review", type="primary"):
                st.success(B.vet_review(cid, pri, notes, name or "vet"))
    with t3:
        if B.AUDIT:
            d = pd.DataFrame(B.AUDIT)
            st.dataframe(d, hide_index=True, use_container_width=True)
            st.download_button("Download history (CSV)", d.to_csv(index=False), "audit_history.csv", "text/csv")
        else:
            st.info("Nothing yet.")

