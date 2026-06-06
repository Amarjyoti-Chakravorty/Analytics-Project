"""
Airline Loyalty — Retention Dashboard
Run with:  streamlit run app.py
Loads pre-computed segments + churn-risk scores (no live model prediction).
"""

import streamlit as st
import pandas as pd
import numpy as np

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(page_title="Airline Retention Dashboard", layout="wide")

# ----------------------------------------------------------------------
# Load data (cached so it only reads once)
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("segments.csv")
    # First column is the loyalty number index
    df = df.rename(columns={df.columns[0]: "Loyalty Number"})
    return df

df = load_data()

# Median CLV used for the value threshold (computed on members that have a value)
_scored_nondormant = df.dropna(subset=["churn_risk"])
_scored_nondormant = _scored_nondormant[~_scored_nondormant["segment"].isin(["Dormant", "Dormant/Lost"])]
MEDIAN_CLV = _scored_nondormant["monetary"].median()

# Segment colours (consistent across the app)
SEG_COLORS = {
    "Champions": "#2e8b57",
    "Loyal Regulars": "#4682b4",
    "At-Risk": "#e8862e",
    "At-Risk/Cooling": "#e8862e",
    "Dormant": "#b22222",
    "Dormant/Lost": "#b22222",
}

# ----------------------------------------------------------------------
# Intervention strategies per segment (the finalised plays)
# ----------------------------------------------------------------------
STRATEGIES = {
    "Champions": [
        "**VIP recognition** — guaranteed status, exclusive perks (lounge, priority, dedicated support). We should cement their loyalty before any risk appears, we cannot lose these members.",
        "**Referral / advocacy reward** — reward Champions for bringing in new members, turn the best customers into an acquisition channel.",
        "**Personalized offers based on their travel patterns** — use each Champion's route/frequency history to send relevant, tailored offers designed for them in particular. Make them feel important",
    ],
    "Loyal Regulars": [
        "**Tier-upgrade path** — The members of this segment who haven't yet unlocked their Nova/Aurora cards (Star-tier), can be shown the path. For example: 'You are close to Nova/Aurora - 3 more flights to upgrade' ",
        "**Redemption encouragement** — regular prompts highlighting redemption options, reminding them of the unused points.. sustained redemption keeps engagement high and churn risk low.",
    ],
    "At-Risk": [
        "**Unused-points reminder ** — Members entering the at-risk zone redeem fewer points, So they can be reminded of their unused points and the immediate perks they can get from them. This will Re-activate the engagement ",
        "**Time-limited offer** — double points / discount on next flight booked within 60 days, to reset recency.",
        "**Feedback outreach** — short incentivised survey can be held for those members with low recency, asking them why they stopped flying",
    ],
    "Dormant": [
        "**Targeted high-CLV reactivation** — one-time aggressive win_back offers like large bonus or deep discount upon reactivating of their plan, for the *higher-CLV* dormant members only.. We let the low CLV dormant members go ",
        "**Suppress from active-member metrics** — flag and exclude fully-dormant members from 'active member' counts and CLV-based VIP rankings, so the value picture is honest.",
    ],
}
# alias the long names to the same strategies
STRATEGIES["At-Risk/Cooling"] = STRATEGIES["At-Risk"]
STRATEGIES["Dormant/Lost"] = STRATEGIES["Dormant"]

SAVE_FIRST_STRATEGY = [
    "**Unused-points redemption reminder** — within 30 days of crossing the risk threshold, remind them of thier unused points and the immediate perks they can get from those points.",
    "**Tiered triage within the group** — rank by CLV: the top tier (highest value) get personal human outreach; the rest get an automated premium offer.",
    "**Survey** - Ask for feedback on the services they are getting, ask them for recomendations for better services",
]

# ----------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------
st.sidebar.title("✈️ Retention Dashboard")
page = st.sidebar.radio("Go to", ["Overview", "Segments", "Save-First Priority", "Member Lookup"])
st.sidebar.markdown("---")
st.sidebar.caption(
    "Pre-computed customer segments and churn-risk scores. "
    "Members without a risk score were outside the prediction model's "
    "(leakage-safe) population — shown as *not scored*."
)

# ----------------------------------------------------------------------
# Helper: who is "save-first"
# ----------------------------------------------------------------------
def save_first_df(threshold=0.5):
    scored = df.dropna(subset=["churn_risk"])
    scored = scored[~scored["segment"].isin(["Dormant", "Dormant/Lost"])]   # exclude dormant
    return scored[(scored["monetary"] >= MEDIAN_CLV) & (scored["churn_risk"] >= threshold)]

# ======================================================================
# PAGE 1 — OVERVIEW
# ======================================================================
if page == "Overview":
    st.title("Customer Retention — Overview")
    st.markdown("A view of the loyalty base by segment, value, and churn risk.")

    sf = save_first_df(0.5)
    total_members = len(df)
    scored = df.dropna(subset=["churn_risk"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total members", f"{total_members:,}")
    c2.metric("Save-first members", f"{len(sf):,}")
    c3.metric("CLV at risk (save-first)", f"${sf['monetary'].sum():,.0f}")
    c4.metric("High-risk (scored)", f"{(scored['churn_risk']>=0.5).sum():,}")

    st.markdown("---")

    colA, colB = st.columns(2)

    with colA:
        st.subheader("Members per segment")
        seg_counts = df["segment"].value_counts()
        st.bar_chart(seg_counts)

    with colB:
        st.subheader("Total CLV per segment")
        seg_clv = df.groupby("segment")["monetary"].sum().sort_values(ascending=False)
        st.bar_chart(seg_clv)

    st.markdown("---")
    st.subheader("Average profile by segment")
    prof = df.groupby("segment").agg(
        members=("monetary", "size"),
        avg_frequency=("frequency", "mean"),
        avg_recency=("recency", "mean"),
        avg_CLV=("monetary", "mean"),
        avg_churn_risk=("churn_risk", "mean"),
    ).round(2)
    st.dataframe(prof, use_container_width=True)

# ======================================================================
# PAGE 2 — SEGMENTS
# ======================================================================
elif page == "Segments":
    st.title("Segment Explorer")

    seg = st.selectbox("Choose a segment", sorted(df["segment"].dropna().unique()))
    seg_df = df[df["segment"] == seg]

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Members", f"{len(seg_df):,}")
    c2.metric("Avg CLV", f"${seg_df['monetary'].mean():,.0f}")
    c3.metric("Avg recency (months)", f"{seg_df['recency'].mean():.1f}")
    avg_risk = seg_df["churn_risk"].mean()
    c4.metric("Avg churn risk", "n/a" if pd.isna(avg_risk) else f"{avg_risk:.0%}")

    st.markdown("---")

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Recommended interventions")
        for s in STRATEGIES.get(seg, ["No strategy defined for this segment."]):
            st.markdown(f"- {s}")

    with right:
        st.subheader("Members in this segment")
        st.caption("Full list of loyalty numbers — scroll, sort, or download.")
        show = seg_df[["Loyalty Number", "frequency", "recency", "monetary", "churn_risk"]].copy()
        show = show.rename(columns={"monetary": "CLV"})
        show = show.sort_values("CLV", ascending=False)
        st.dataframe(show, use_container_width=True, height=400)
        st.download_button(
            "Download this segment's members (CSV)",
            show.to_csv(index=False).encode("utf-8"),
            file_name=f"{seg.replace('/', '_')}_members.csv",
            mime="text/csv",
        )

# ======================================================================
# PAGE 3 — SAVE-FIRST PRIORITY
# ======================================================================
elif page == "Save-First Priority":
    st.title("Save-First Priority List")
    st.markdown(
        "High-value **and** high-risk members — where retention spend recovers the most value. "
        "Adjust the risk threshold to widen or narrow the list."
    )

    threshold = st.slider("Churn-risk threshold", 0.30, 0.90, 0.50, 0.05)
    sf = save_first_df(threshold).sort_values("monetary", ascending=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Members flagged", f"{len(sf):,}")
    c2.metric("Total CLV at risk", f"${sf['monetary'].sum():,.0f}")
    c3.metric("Avg CLV each", f"${sf['monetary'].mean():,.0f}" if len(sf) else "$0")

    st.markdown("**Recommended plays for this group:**")
    for s in SAVE_FIRST_STRATEGY:
        st.markdown(f"- {s}")

    st.markdown("---")
    st.subheader("Priority members (sorted by CLV — act top-down)")
    show = sf[["Loyalty Number", "segment", "monetary", "churn_risk", "recency", "frequency"]].copy()
    show = show.rename(columns={"monetary": "CLV", "churn_risk": "churn risk"})
    st.dataframe(show, use_container_width=True, height=420)
    st.download_button(
        "Download save-first list (CSV)",
        show.to_csv(index=False).encode("utf-8"),
        file_name="save_first_members.csv",
        mime="text/csv",
    )

# ======================================================================
# PAGE 4 — MEMBER LOOKUP
# ======================================================================
elif page == "Member Lookup":
    st.title("Member Lookup")
    st.markdown("Enter a loyalty number to see that member's segment, value, risk, and recommended action.")

    member_id = st.text_input("Loyalty Number")

    if member_id:
        try:
            mid = int(member_id)
            row = df[df["Loyalty Number"] == mid]
        except ValueError:
            row = pd.DataFrame()

        if len(row) == 0:
            st.warning("No member found with that loyalty number.")
        else:
            r = row.iloc[0]
            seg = r["segment"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Segment", seg)
            c2.metric("CLV", f"${r['monetary']:,.0f}")
            c3.metric("Recency (months)", f"{int(r['recency'])}")
            c4.metric("Churn risk", "Not scored" if pd.isna(r["churn_risk"]) else f"{r['churn_risk']:.0%}")

            # Is this a save-first member?
            if (not pd.isna(r["churn_risk"]) and r["segment"] not in ["Dormant", "Dormant/Lost"] and r["monetary"] >= MEDIAN_CLV and r["churn_risk"] >= 0.5):
                st.error("⚠️ This member is **SAVE-FIRST**: high value AND high churn risk — act urgently.")
                st.markdown("**Recommended plays:**")
                for s in SAVE_FIRST_STRATEGY:
                    st.markdown(f"- {s}")
            else:
                st.success(f"Recommended actions for **{seg}**:")
                for s in STRATEGIES.get(seg, ["No strategy defined."]):
                    st.markdown(f"- {s}")