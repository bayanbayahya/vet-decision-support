import html
import pandas as pd, streamlit as st
import backend as B

st.set_page_config(page_title="VetCare Emergency Assistant", page_icon="🐾", layout="centered")
st.markdown("""<style>
.block-container{max-width:860px;padding-top:1rem}
.hero{text-align:center;padding:1.6rem 1rem;background:linear-gradient(135deg,#1e3a8a,#3b82f6);color:#fff;border-radius:14px;margin-bottom:1.2rem}
.hero h1{color:#fff;margin:.2rem 0;font-size:2rem} .hero p{margin:0;opacity:.95}
.big{border-radius:12px;padding:1.1rem 1.3rem;margin:.6rem 0;border-left:12px solid var(--c);background:var(--b)}
.big .t{font-size:1.7rem;font-weight:800;color:var(--c)} .big .s{font-size:1.05rem;color:#222;margin-top:.3rem}
.stButton>button{border-radius:10px;font-weight:600}
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("page", "home"); ss.setdefault("case", None)
def go(p): ss.page = p

EMERG = {"Not sure / mild signs": "", "Difficulty breathing": "struggling to breathe", "Seizure / fits": "had a seizure",
         "Heavy bleeding": "heavy bleeding", "Collapsed / cannot stand": "collapsed cannot stand", "Poisoning": "possible poison",
         "Vomiting or diarrhea": "vomiting and diarrhea", "Skin itching / rash": "itching scratching skin rashes",
         "Eye problem": "watery eye eye discharge", "Not eating / tired": "loss of appetite tiredness"}
LEVEL = {"EMERGENCY": ("#c62828", "#fdecea", "🚨 This looks like an EMERGENCY", "Please contact a veterinarian now."),
         "POSSIBLY NOT AN EMERGENCY": ("#2e7d32", "#e8f5e9", "✅ Probably not an emergency", "Keep watching your animal. If it gets worse, treat it as an emergency."),
         "UNAVAILABLE": ("#546e7a", "#eceff1", "❓ We could not tell", "Not enough information. Please add details or call a vet.")}

st.markdown("<div class='hero'><div style='font-size:2.2rem'>🐾</div><h1>VetCare Emergency Assistant</h1><p>Tell us what is happening and we will guide you</p></div>", unsafe_allow_html=True)
nav = st.columns(4)
for c, (k, label) in zip(nav, [("home", "🏠 Home"), ("report", "🚨 Report"), ("clinics", "🏥 Clinics"), ("vet", "🩺 Vet area")]):
    c.button(label, on_click=go, args=(k,), use_container_width=True, type="primary" if ss.page == k else "secondary")
st.divider()

def result_view(r):
    col, bg, title, sub = LEVEL[r["level"]]
    st.markdown(f"<div class='big' style='--c:{col};--b:{bg}'><div class='t'>{title}</div><div class='s'>{sub}</div></div>", unsafe_allow_html=True)
    st.write(B.explain(r))
    g = r["guidance"]
    st.subheader("What to do now")
    if g: st.info(f"**{g['topic']}** - {g['text']}")
    else: st.warning("Please contact a veterinary professional.")
    if r["clinics"]:
        st.subheader("Nearest clinics")
        for m, n, a, s, ph in r["clinics"][:3]:
            st.write(f"**{n}** - {a} · {m} min away · {s} · 📞 {ph}")
    with st.expander("More details"):
        st.write(f"Case number: **{r['case_id']}** (version {r['version']})")
        st.write(f"Priority (provisional, a vet confirms): **{r['vet_priority'] or r['draft_priority']}**")
        if r["p_dangerous"] is not None: st.write(f"Estimated risk: {r['p_dangerous']:.0%}")
        for x in r["urgent_reasons"]: st.error(x)
        st.write("Questions a vet may ask: " + " · ".join(r["questions"]))
    st.button("Add more information to this case", on_click=go, args=("report",))

if ss.page == "home":
    st.markdown("### Is your animal in danger right now?")
    st.button("🚨  REPORT AN EMERGENCY", on_click=go, args=("report",), type="primary", use_container_width=True)
    c1, c2 = st.columns(2)
    c1.button("🏥 Find a clinic", on_click=go, args=("clinics",), use_container_width=True)
    c2.button("🩺 Vet area", on_click=go, args=("vet",), use_container_width=True)
    st.markdown("**How it works**\n1. Tell us the animal and what you see\n2. We check for danger signs and estimate the risk\n3. You get clear steps and the nearest suitable clinic\n4. A veterinarian can review your case")
    if ss.case in B.CASES:
        st.divider(); st.subheader("Your last case"); result_view(B.CASES[ss.case])
    st.caption("This tool supports, and never replaces, a veterinarian.")

elif ss.page == "report":
    st.header("🚨 Report an emergency")
    prev = B.CASES.get(ss.case) if ss.case else None
    with st.form("f"):
        species = st.selectbox("1. What animal is it?", B.SPECIES, index=B.SPECIES.index(prev["species"]) if prev else B.SPECIES.index("dog"))
        kind = st.selectbox("2. What is happening?", list(EMERG))
        text = st.text_area("3. Tell us more in your own words (optional)", placeholder="e.g. he is throwing up and will not eat")
        area = st.selectbox("4. Where are you?", B.AREAS)
        with st.expander("Extra details (optional)"):
            temp = st.number_input("Temperature in °F (0 = unknown)", 0.0, 115.0, 0.0, step=0.1)
            age = st.selectbox("Age", ["young", "adult", "old"], index=1)
            picked = st.multiselect("Pick symptoms from the list", sorted(B.keep))
            phone = st.text_input("Phone number (stays on this device)")
        ok = st.form_submit_button("Check now", type="primary", use_container_width=True)
    if ok:
        try:
            r = B.assess(species, EMERG[kind] + " " + text, picked, temp or None, age, area, phone, ss.case if ss.case in B.CASES else None)
            ss.case = r["case_id"]
        except Exception as ex:
            st.error(f"We could not complete the check ({ex}). Please contact a veterinarian directly.")
    if ss.case in B.CASES: result_view(B.CASES[ss.case])
    if ss.case: st.button("Start a new case", on_click=lambda: ss.update(case=None))

elif ss.page == "clinics":
    st.header("🏥 Find a clinic")
    sp = st.selectbox("Animal", B.SPECIES, index=B.SPECIES.index("dog")); ar = st.selectbox("Your area", B.AREAS)
    rows = B.find_clinics(sp, ar)
    if rows:
        for m, n, a, s, ph in rows: st.write(f"**{n}** - {a} · {m} min · {s} · 📞 {ph}")
    else: st.info("No suitable clinic found. Please call a veterinarian directly.")
    st.caption("Demo clinic list.")

else:
    st.header("🩺 Vet area")
    t1, t2, t3 = st.tabs(["Cases waiting", "Review a case", "History"])
    cs = list(B.CASES.values()); order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3, "Unknown": 4}
    with t1:
        a, b, c = st.columns(3); a.metric("Cases", len(cs)); b.metric("Emergencies", sum(x["level"] == "EMERGENCY" for x in cs)); c.metric("Awaiting review", sum(not x["vet_priority"] for x in cs))
        if cs:
            df = pd.DataFrame([dict(Case=x["case_id"], Animal=x["species"], Result=x["level"], Priority=x["vet_priority"] or x["draft_priority"],
                                    Status="Reviewed" if x["vet_priority"] else "Waiting", Symptoms=", ".join(x["symptoms"])) for x in cs])
            st.dataframe(df.sort_values("Priority", key=lambda s: s.map(order)), hide_index=True, use_container_width=True)
        else: st.info("No cases yet.")
    with t2:
        if not cs: st.info("No cases yet.")
        else:
            cid = st.selectbox("Case", list(B.CASES)); c = B.CASES[cid]
            st.write(f"**{c['species']}** · {', '.join(c['symptoms']) or 'no recognised symptoms'} · system result: {c['level']} · draft priority: {c['draft_priority']}")
            opts = ["Critical", "High", "Medium", "Low"]
            pri = st.selectbox("Confirmed priority", opts, index=opts.index(c["vet_priority"] or (c["draft_priority"] if c["draft_priority"] in opts else "Medium")))
            name = st.text_input("Vet name"); notes = st.text_area("Notes", value=c["vet_notes"])
            if st.button("Save review", type="primary"): st.success(B.vet_review(cid, pri, notes, name or "vet"))
    with t3:
        if B.AUDIT:
            d = pd.DataFrame(B.AUDIT); st.dataframe(d, hide_index=True, use_container_width=True)
            st.download_button("Download history (CSV)", d.to_csv(index=False), "history.csv", "text/csv")
        else: st.info("Nothing yet.")
