import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import defaultdict
from predict import predict

st.set_page_config(
    page_title="Ad Channel Manager",
    page_icon="📢",
    layout="wide"
)

INTENT_COLOR = {
    "Promotional":   "#e74c3c",
    "Informational": "#3498db",
    "Neutral":       "#95a5a6",
}

st.title("📢 Managing Advertisement Channels")
st.caption("NLP-based Ad Intent Classifier | REVA University — B22EA0602")

# ── Tabs ────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔍 Single Ad Analysis", "📊 Batch Channel Report"])

# ── Tab 1: Single Ad ─────────────────────────────────────
with tab1:
    st.subheader("Analyze a Single Advertisement")
    ad_text = st.text_area("Enter advertisement text:", height=100,
                            placeholder="e.g. Get 50% off on Nike shoes this weekend only!")

    if st.button("Analyze", use_container_width=True):
        if ad_text.strip():
            with st.spinner("Analyzing..."):
                result = predict(ad_text)

            col1, col2, col3 = st.columns(3)
            color = INTENT_COLOR.get(result["intent"], "#333")

            col1.metric("Intent", result["intent"])
            col2.metric("Confidence", f"{result['confidence']*100:.1f}%")
            col3.metric("Brands Found", len(result["brands"]))

            st.markdown(f"""
            <div style='background:{color}22; border-left:5px solid {color};
                         padding:14px; border-radius:6px; margin-top:10px'>
                <b>Intent:</b> <span style='color:{color}'>{result['intent']}</span><br>
                <b>Brands / Products:</b> {', '.join(result['brands']) if result['brands'] else 'None detected'}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("Please enter some text first.")

# ── Tab 2: Batch Analysis ────────────────────────────────
with tab2:
    st.subheader("Paste Multiple Ads — one per line")
    batch_text = st.text_area("Advertisement lines:", height=200,
                               placeholder="Ad 1\nAd 2\nAd 3...")

    if st.button("Run Batch Analysis", use_container_width=True):
        lines = [l.strip() for l in batch_text.strip().split("\n") if l.strip()]
        if not lines:
            st.warning("Please enter at least one ad.")
        else:
            with st.spinner(f"Analyzing {len(lines)} ads..."):
                results = []
                brand_stats = defaultdict(lambda: {"count": 0, "scores": [], "intents": []})
                SCORE_MAP   = {"Promotional": 2, "Informational": 1, "Neutral": 0}

                for line in lines:
                    r = predict(line)
                    results.append({
                        "Ad Text": line[:80] + ("..." if len(line) > 80 else ""),
                        "Intent":  r["intent"],
                        "Confidence": f"{r['confidence']*100:.1f}%",
                        "Brands":  ", ".join(r["brands"]) or "—",
                    })
                    for b in r["brands"]:
                        brand_stats[b]["count"] += 1
                        brand_stats[b]["scores"].append(SCORE_MAP[r["intent"]])
                        brand_stats[b]["intents"].append(r["intent"])

            # Results table
            df_results = pd.DataFrame(results)
            st.dataframe(df_results, use_container_width=True)

            # Intent distribution pie
            col1, col2 = st.columns(2)
            intent_counts = df_results["Intent"].value_counts().reset_index()
            intent_counts.columns = ["Intent", "Count"]

            with col1:
                fig_pie = px.pie(
                    intent_counts, values="Count", names="Intent",
                    color="Intent",
                    color_discrete_map=INTENT_COLOR,
                    title="Intent Distribution"
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            # Top brands bar chart
            if brand_stats:
                brand_rows = []
                for brand, stats in brand_stats.items():
                    avg_score = sum(stats["scores"]) / len(stats["scores"])
                    top_intent = max(set(stats["intents"]), key=stats["intents"].count)
                    brand_rows.append({
                        "Brand":       brand,
                        "Mentions":    stats["count"],
                        "Avg Score":   round(avg_score, 2),
                        "Top Intent":  top_intent,
                    })
                df_brands = pd.DataFrame(brand_rows).sort_values("Mentions", ascending=False).head(10)

                with col2:
                    fig_bar = px.bar(
                        df_brands, x="Brand", y="Mentions",
                        color="Top Intent",
                        color_discrete_map=INTENT_COLOR,
                        title="Top Brands by Mention Count",
                        text="Mentions"
                    )
                    fig_bar.update_traces(textposition="outside")
                    st.plotly_chart(fig_bar, use_container_width=True)

                st.subheader("📋 Top Brands Channel Report")
                st.dataframe(df_brands, use_container_width=True)