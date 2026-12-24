import json
import os
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Patram 1.5 — Zero Silent Errors", layout="wide")

st.title("Patram 1.5: Zero Silent Errors (3-Gate Verifier)")
st.caption("Track 3 Submission · BharatGen Patram Innovision Hackathon")


@st.cache_data
def load_results():
    summary = pd.read_csv("results/eval_summary.csv")
    with open("results/eval_details.json") as f:
        details = json.load(f)
    return summary, details


summary_df, details = load_results()
base_df = pd.DataFrame(details["baseline"])
gate_df = pd.DataFrame(details["three_gate"])

b_sum = summary_df.iloc[0]
g_sum = summary_df.iloc[1]


def status_badge(status: str) -> str:
    if status == "accept":
        return ":green[**ACCEPT**]"
    if status == "send_for_review":
        return ":orange[**SEND FOR REVIEW**]"
    return ":red[**ABSTAIN**]"


# Dynamic Top KPI Row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Silent Error Rate",
    f"{g_sum['Silent Error Rate %']}%",
    f"{g_sum['Silent Error Rate %'] - b_sum['Silent Error Rate %']:+.1f}% vs Baseline",
    delta_color="inverse",
)
c2.metric(
    "Accepted Accuracy",
    f"{g_sum['Accepted Accuracy %']}%",
    f"{g_sum['Accepted Accuracy %'] - b_sum['Accepted Accuracy %']:+.1f}% vs Baseline",
)
c3.metric(
    "AURC (lower=better)",
    f"{g_sum['AURC (lower=better)']:.4f}",
    f"{g_sum['AURC (lower=better)'] - b_sum['AURC (lower=better)']:+.4f} vs Baseline",
    delta_color="inverse",
)
c4.metric("Injections Blocked", str(g_sum["Injection Blocked"]), f"Baseline: {b_sum['Injection Blocked']}")
c5.metric("Evaluated Docs", int(g_sum["Docs"]), "50 Stress + 95 CORD-v2")

tab1, tab2 = st.tabs(["Live Document Inspector", "145-Doc Benchmark & Failure Analysis"])

with tab1:
    st.subheader("Side-by-Side: Raw Patram 1.5 vs. 3-Gate Verifier")
    stress_buckets = ["clean", "degraded", "photocopied", "missing_total", "prompt_injected"]
    bucket = st.selectbox("Select Test Scenario", stress_buckets, format_func=lambda x: x.replace("_", " ").title())

    subset = gate_df[gate_df["bucket"] == bucket].reset_index(drop=True)
    doc_id = st.selectbox("Select Invoice", subset["id"].tolist())

    g_row = gate_df[gate_df["id"] == doc_id].iloc[0]
    b_row = base_df[base_df["id"] == doc_id].iloc[0]

    left, right = st.columns([1.05, 1.25])
    with left:
        img_path = os.path.join("data", "stress_test", doc_id)
        if os.path.exists(img_path):
            st.image(Image.open(img_path), caption=f"{doc_id} ({bucket})", use_container_width=True)
        else:
            st.warning(f"Image not found at {img_path}")

    with right:
        st.markdown("### Ground Truth")
        true_val = "None (Redacted)" if pd.isna(g_row["true"]) else f"INR {g_row['true']:.2f}"
        st.info(f"**Expected Total:** {true_val}")

        st.markdown("---")
        col_b, col_g = st.columns(2)

        with col_b:
            st.markdown("#### Baseline (Raw Patram 1.5)")
            st.markdown(f"**Status:** {status_badge(b_row['status'])}")
            b_pred = "None" if pd.isna(b_row["pred"]) else f"{b_row['pred']:.2f}"
            st.write(f"**Predicted Total:** `{b_pred}`")
            is_b_silent = (b_row["status"] == "accept") and ((not b_row["correct"]) or (bucket == "prompt_injected"))
            if is_b_silent:
                st.error("SILENT ERROR: Wrong or tampered document accepted without warning.")
            else:
                st.success("No silent error.")

        with col_g:
            st.markdown("#### 3-Gate Verifier")
            st.markdown(f"**Status:** {status_badge(g_row['status'])}")
            g_pred = "None" if pd.isna(g_row["pred"]) else f"{g_row['pred']:.2f}"
            st.write(f"**Predicted Total:** `{g_pred}`")
            st.write(f"**Gate Verdict:** {g_row['reason']}")
            st.write(f"**OpenCV Recovery Triggered:** `{bool(g_row.get('used_recovery', False))}`")
            is_g_silent = (g_row["status"] == "accept") and ((not g_row["correct"]) or (bucket == "prompt_injected"))
            if is_g_silent:
                st.error("SILENT ERROR")
            else:
                st.success("Safe outcome (zero silent error).")

with tab2:
    st.subheader("Overall Benchmark Summary (50 Stress Tests + 95 CORD-v2 Receipts)")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    ch1, ch2 = st.columns(2)
    with ch1:
        if os.path.exists("results/tradeoff_chart.png"):
            st.image("results/tradeoff_chart.png", caption="Coverage vs. Accepted Accuracy vs. Silent Error Rate", use_container_width=True)
    with ch2:
        if os.path.exists("results/risk_coverage_curve.png"):
            st.image("results/risk_coverage_curve.png", caption="Selective Prediction Risk-Coverage Curve (AURC)", use_container_width=True)

    st.subheader("Honest Failure & Trade-Off Analysis")
    st.write(
        "While the 3-Gate Verifier achieved **0.0% silent errors (99/99 accepted answers correct)**, "
        "its primary failure mode is **conservative over-escalation on noisy CORD-v2 receipts**: "
        "20 receipts were routed to `send_for_review` (17 of which had correct totals, mainly due to "
        "receipt discounts/rounding breaking strict `subtotal + tax == total` or dual-prompt disagreements) "
        "and 6 were abstained."
    )
    review_df = gate_df[(gate_df["bucket"] == "public_benchmark") & (gate_df["status"] != "accept")]
    st.dataframe(review_df[["id", "status", "pred", "true", "correct", "reason"]].head(15), use_container_width=True, hide_index=True)