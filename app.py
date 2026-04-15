"""
Social Media Sentiment Analysis Dashboard
==========================================
A comprehensive, interactive dashboard for analyzing sentiment across
social media platforms using VADER and TextBlob NLP engines.

Run with: streamlit run app.py
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io
import base64

from data_generator import generate_data
from sentiment_analyzer import analyze_dataframe, get_sentiment_emoji
from utils import (
    SENTIMENT_COLORS, PLATFORM_COLORS, TOPIC_COLORS, NEON_GRADIENT,
    ACCENT_PRIMARY, ACCENT_SECONDARY, TEXT_PRIMARY, TEXT_SECONDARY,
    apply_chart_theme, format_number, format_percent,
)


# ─── Page Configuration ────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Social Pulse · Sentiment Dashboard",
    # page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ─── Data Loading & Caching ────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_and_analyze_data():
    """Generate synthetic data and run sentiment analysis."""
    with st.spinner("🔄 Generating data & running sentiment analysis..."):
        df = generate_data(n_posts=600, seed=42)
        df = analyze_dataframe(df, text_column="text")
    return df


df = load_and_analyze_data()


# ─── Sidebar Filters ───────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 0.5rem 0;">
        <span style="font-size: 2.5rem;">📊</span>
        <h2 style="background: linear-gradient(135deg, #7C4DFF, #448AFF, #00BCD4);
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                    font-weight: 800; margin: 0.3rem 0 0 0; font-size: 1.3rem;">
            Social Pulse
        </h2>
        <p style="color: #B0B0B0; font-size: 0.78rem; margin-top: 0.2rem;">
            Sentiment Analysis Engine
        </p>
    </div>
    <hr style="border: none; height: 1px; background: rgba(255,255,255,0.08); margin: 1rem 0;">
    """, unsafe_allow_html=True)

    # Platform filter
    st.markdown("##### 🌐 Platforms")
    selected_platforms = st.multiselect(
        "Select platforms",
        options=df["platform"].unique().tolist(),
        default=df["platform"].unique().tolist(),
        label_visibility="collapsed",
    )

    # Topic filter
    st.markdown("##### 📂 Topics")
    selected_topics = st.multiselect(
        "Select topics",
        options=df["topic"].unique().tolist(),
        default=df["topic"].unique().tolist(),
        label_visibility="collapsed",
    )

    # Date range
    st.markdown("##### 📅 Date Range")
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    date_range = st.date_input(
        "Select date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        label_visibility="collapsed",
    )

    # Sentiment filter
    st.markdown("##### 🎭 Sentiment")
    selected_sentiments = st.multiselect(
        "Select sentiments",
        options=["Positive", "Negative", "Neutral"],
        default=["Positive", "Negative", "Neutral"],
        label_visibility="collapsed",
    )

    st.markdown("""
    <hr style="border: none; height: 1px; background: rgba(255,255,255,0.08); margin: 1rem 0;">
    <div style="text-align:center; padding: 0.5rem 0;">
        <p style="color: #666; font-size: 0.7rem;">
            Powered by VADER + TextBlob<br>
            Built with Streamlit & Plotly
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─── Apply Filters ─────────────────────────────────────────────────────────────

filtered_df = df.copy()

if selected_platforms:
    filtered_df = filtered_df[filtered_df["platform"].isin(selected_platforms)]
if selected_topics:
    filtered_df = filtered_df[filtered_df["topic"].isin(selected_topics)]
if selected_sentiments:
    filtered_df = filtered_df[filtered_df["sentiment_label"].isin(selected_sentiments)]

# Date range filtering
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered_df = filtered_df[
        (filtered_df["date"].dt.date >= start_date) &
        (filtered_df["date"].dt.date <= end_date)
    ]


# ─── Dashboard Header ──────────────────────────────────────────────────────────

st.markdown("""
<div class="dashboard-header">
    <h1> Social Media Sentiment Dashboard</h1>
    <p>Real-time NLP analysis across platforms · Powered by VADER & TextBlob</p>
</div>
""", unsafe_allow_html=True)


# ─── KPI Metrics Row ───────────────────────────────────────────────────────────

if len(filtered_df) == 0:
    st.warning("⚠️ No data matches your current filters. Adjust the sidebar filters to see results.")
    st.stop()

# Compute KPIs
total_posts = len(filtered_df)
avg_sentiment = filtered_df["sentiment_score"].mean()
total_engagement = filtered_df["likes"].sum() + filtered_df["shares"].sum() + filtered_df["comments"].sum()
positive_pct = len(filtered_df[filtered_df["sentiment_label"] == "Positive"]) / total_posts * 100
negative_pct = len(filtered_df[filtered_df["sentiment_label"] == "Negative"]) / total_posts * 100

# Find best/worst topics
topic_sentiment = filtered_df.groupby("topic")["sentiment_score"].mean()
best_topic = topic_sentiment.idxmax() if len(topic_sentiment) > 0 else "N/A"
worst_topic = topic_sentiment.idxmin() if len(topic_sentiment) > 0 else "N/A"

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div class="metric-card purple">
        <div class="metric-label">Total Posts</div>
        <div class="metric-value">{format_number(total_posts)}</div>
        <div class="metric-detail">across {len(filtered_df['platform'].unique())} platforms</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    score_emoji = "😊" if avg_sentiment >= 60 else "😐" if avg_sentiment >= 40 else "😠"
    st.markdown(f"""
    <div class="metric-card blue">
        <div class="metric-label">Avg Sentiment Score</div>
        <div class="metric-value">{avg_sentiment:.1f} {score_emoji}</div>
        <div class="metric-detail">out of 100 (compound)</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card green">
        <div class="metric-label">Positive Rate</div>
        <div class="metric-value">{positive_pct:.1f}%</div>
        <div class="metric-detail">{len(filtered_df[filtered_df['sentiment_label'] == 'Positive'])} positive posts</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card red">
        <div class="metric-label">Negative Rate</div>
        <div class="metric-value">{negative_pct:.1f}%</div>
        <div class="metric-detail">{len(filtered_df[filtered_df['sentiment_label'] == 'Negative'])} negative posts</div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class="metric-card yellow">
        <div class="metric-label">Total Engagement</div>
        <div class="metric-value">{format_number(total_engagement)}</div>
        <div class="metric-detail">likes + shares + comments</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='margin-top: 1.5rem'></div>", unsafe_allow_html=True)


# ─── Row 1: Sentiment Distribution + Sentiment Over Time ───────────────────────

row1_col1, row1_col2 = st.columns([1, 2])

with row1_col1:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🎯 Sentiment Distribution</div>', unsafe_allow_html=True)

    sentiment_counts = filtered_df["sentiment_label"].value_counts()
    fig_donut = go.Figure(data=[go.Pie(
        labels=sentiment_counts.index,
        values=sentiment_counts.values,
        hole=0.65,
        marker=dict(
            colors=[SENTIMENT_COLORS.get(s, "#999") for s in sentiment_counts.index],
            line=dict(color="rgba(14, 17, 23, 1)", width=3),
        ),
        textinfo="label+percent",
        textfont=dict(size=12, color=TEXT_PRIMARY),
        hovertemplate="<b>%{label}</b><br>Posts: %{value}<br>Share: %{percent}<extra></extra>",
    )])

    # Add center text
    fig_donut.add_annotation(
        text=f"<b>{total_posts}</b><br><span style='font-size:11px;color:#B0B0B0'>Posts</span>",
        showarrow=False, font=dict(size=22, color=TEXT_PRIMARY),
    )

    fig_donut = apply_chart_theme(fig_donut, height=350)
    fig_donut.update_layout(showlegend=False, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

with row1_col2:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📈 Sentiment Trend Over Time</div>', unsafe_allow_html=True)

    daily = filtered_df.copy()
    daily["day"] = daily["date"].dt.date
    daily_sentiment = daily.groupby(["day", "sentiment_label"]).size().reset_index(name="count")

    fig_timeline = px.area(
        daily_sentiment,
        x="day", y="count",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        labels={"day": "", "count": "Posts", "sentiment_label": "Sentiment"},
    )

    fig_timeline.update_traces(
        line=dict(width=2),
        fillcolor=None,
    )

    # Make fills semi-transparent
    for trace in fig_timeline.data:
        color = trace.line.color
        if color:
            # Convert hex to rgba with low opacity
            r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
            trace.fillcolor = f"rgba({r},{g},{b},0.1)"

    fig_timeline = apply_chart_theme(fig_timeline, height=350)
    fig_timeline.update_layout(
        legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=40, b=40),
    )
    st.plotly_chart(fig_timeline, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)


# ─── Row 2: Platform Comparison + Topic Analysis ───────────────────────────────

row2_col1, row2_col2 = st.columns(2)

with row2_col1:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🌐 Platform Sentiment Comparison</div>', unsafe_allow_html=True)

    platform_sentiment = filtered_df.groupby(["platform", "sentiment_label"]).size().reset_index(name="count")

    fig_platform = px.bar(
        platform_sentiment,
        x="platform", y="count",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        barmode="group",
        labels={"platform": "", "count": "Posts", "sentiment_label": "Sentiment"},
    )

    fig_platform.update_traces(
        marker_line_width=0,
        opacity=0.9,
    )

    fig_platform = apply_chart_theme(fig_platform, height=380)
    fig_platform.update_layout(
        legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="left", x=0),
        bargap=0.25,
        bargroupgap=0.1,
    )
    st.plotly_chart(fig_platform, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

with row2_col2:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📂 Topic Sentiment Ranking</div>', unsafe_allow_html=True)

    topic_avg = filtered_df.groupby("topic").agg(
        avg_score=("sentiment_score", "mean"),
        count=("sentiment_score", "count"),
    ).reset_index().sort_values("avg_score", ascending=True)

    fig_topic = go.Figure()

    fig_topic.add_trace(go.Bar(
        x=topic_avg["avg_score"],
        y=topic_avg["topic"],
        orientation="h",
        marker=dict(
            color=topic_avg["avg_score"],
            colorscale=[[0, "#FF4560"], [0.5, "#FEB019"], [1, "#00E396"]],
            line=dict(width=0),
        ),
        text=[f"{v:.1f}" for v in topic_avg["avg_score"]],
        textposition="outside",
        textfont=dict(color=TEXT_PRIMARY, size=12),
        hovertemplate="<b>%{y}</b><br>Avg Score: %{x:.1f}<extra></extra>",
    ))

    fig_topic.add_vline(x=50, line_dash="dash", line_color="rgba(255,255,255,0.15)", line_width=1)

    fig_topic = apply_chart_theme(fig_topic, height=380)
    fig_topic.update_layout(
        xaxis=dict(title="Average Sentiment Score", range=[0, 85]),
        yaxis=dict(title=""),
        showlegend=False,
    )
    st.plotly_chart(fig_topic, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)


# ─── Row 3: Heatmap + Word Cloud ───────────────────────────────────────────────

row3_col1, row3_col2 = st.columns(2)

with row3_col1:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🗺️ Sentiment Heatmap (Platform × Topic)</div>', unsafe_allow_html=True)

    heatmap_data = filtered_df.pivot_table(
        values="sentiment_score",
        index="topic",
        columns="platform",
        aggfunc="mean",
    ).round(1)

    fig_heatmap = go.Figure(data=go.Heatmap(
        z=heatmap_data.values,
        x=heatmap_data.columns.tolist(),
        y=heatmap_data.index.tolist(),
        colorscale=[[0, "#FF4560"], [0.35, "#FF8A65"], [0.5, "#FEB019"], [0.65, "#81C784"], [1, "#00E396"]],
        text=heatmap_data.values,
        texttemplate="%{text:.1f}",
        textfont=dict(size=13, color="white"),
        hovertemplate="<b>%{y}</b> on <b>%{x}</b><br>Avg Score: %{z:.1f}<extra></extra>",
        colorbar=dict(
            title=dict(text="Score", font=dict(color=TEXT_SECONDARY, size=11)),
            tickfont=dict(color=TEXT_SECONDARY, size=10),
            thickness=12,
            len=0.8,
        ),
    ))

    fig_heatmap = apply_chart_theme(fig_heatmap, height=380)
    fig_heatmap.update_layout(
        xaxis=dict(title="", side="bottom"),
        yaxis=dict(title="", autorange="reversed"),
    )
    st.plotly_chart(fig_heatmap, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

with row3_col2:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">☁️ Word Cloud — Most Frequent Terms</div>', unsafe_allow_html=True)

    # Generate word cloud
    all_text = " ".join(filtered_df["text"].tolist())

    # Remove common stop words and short words
    stop_words = {
        "the", "is", "in", "it", "to", "and", "a", "of", "for", "on", "with", "this",
        "that", "are", "was", "has", "have", "had", "be", "been", "being", "do", "does",
        "did", "an", "at", "by", "from", "or", "but", "not", "so", "if", "my", "me",
        "we", "you", "your", "our", "just", "its", "im", "ive", "dont", "cant", "about",
        "like", "get", "got", "going", "than", "what", "how", "who", "which", "when",
        "where", "will", "would", "could", "should", "more", "much", "very", "really",
        "also", "even", "up", "out", "all", "been", "into", "over", "after", "before",
    }

    def color_func(word, font_size, position, orientation, random_state=None, **kwargs):
        """Color words based on a gradient."""
        colors = ["#7C4DFF", "#448AFF", "#00BCD4", "#00E396", "#FEB019", "#FF6D00", "#F50057"]
        import random as rnd
        return rnd.choice(colors)

    wc = WordCloud(
        width=600, height=350,
        background_color=None,
        mode="RGBA",
        max_words=80,
        max_font_size=80,
        min_font_size=12,
        stopwords=stop_words,
        color_func=color_func,
        prefer_horizontal=0.8,
        relative_scaling=0.5,
        margin=10,
    ).generate(all_text)

    # Convert to image
    fig_wc, ax = plt.subplots(figsize=(6, 3.5), facecolor="none")
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig_wc.patch.set_alpha(0)

    buf = io.BytesIO()
    fig_wc.savefig(buf, format="png", bbox_inches="tight", transparent=True, dpi=150)
    plt.close(fig_wc)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode()

    st.markdown(
        f'<div style="text-align:center;"><img src="data:image/png;base64,{img_b64}" '
        f'style="max-width:100%; border-radius: 10px;" /></div>',
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)


# ─── Row 4: Engagement vs Sentiment + Subjectivity Distribution ────────────────

row4_col1, row4_col2 = st.columns(2)

with row4_col1:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">💬 Engagement vs Sentiment Score</div>', unsafe_allow_html=True)

    scatter_df = filtered_df.copy()
    scatter_df["total_engagement"] = scatter_df["likes"] + scatter_df["shares"] + scatter_df["comments"]

    fig_scatter = px.scatter(
        scatter_df,
        x="sentiment_score",
        y="total_engagement",
        color="platform",
        color_discrete_map=PLATFORM_COLORS,
        size="likes",
        size_max=18,
        opacity=0.7,
        labels={
            "sentiment_score": "Sentiment Score",
            "total_engagement": "Total Engagement",
            "platform": "Platform",
        },
        hover_data={"topic": True, "likes": True},
    )

    fig_scatter = apply_chart_theme(fig_scatter, height=400)
    fig_scatter.update_layout(
        legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="left", x=0),
    )
    st.plotly_chart(fig_scatter, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

with row4_col2:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🔬 VADER vs TextBlob Comparison</div>', unsafe_allow_html=True)

    fig_compare = px.scatter(
        filtered_df,
        x="vader_compound",
        y="tb_polarity",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        opacity=0.6,
        labels={
            "vader_compound": "VADER Compound Score",
            "tb_polarity": "TextBlob Polarity",
            "sentiment_label": "Sentiment",
        },
    )

    # Add diagonal reference line
    fig_compare.add_shape(
        type="line", x0=-1, y0=-1, x1=1, y1=1,
        line=dict(color="rgba(255,255,255,0.1)", width=1, dash="dash"),
    )

    fig_compare = apply_chart_theme(fig_compare, height=400)
    fig_compare.update_layout(
        legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="left", x=0),
        xaxis=dict(range=[-1.05, 1.05]),
        yaxis=dict(range=[-1.05, 1.05]),
    )
    st.plotly_chart(fig_compare, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)


# ─── Row 5: Subjectivity + Engagement by Platform ──────────────────────────────

row5_col1, row5_col2 = st.columns(2)

with row5_col1:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🎨 Subjectivity Distribution by Topic</div>', unsafe_allow_html=True)

    fig_subj = px.box(
        filtered_df,
        x="topic",
        y="tb_subjectivity",
        color="topic",
        color_discrete_map=TOPIC_COLORS,
        labels={"topic": "", "tb_subjectivity": "Subjectivity (0=Objective, 1=Subjective)"},
    )

    fig_subj.update_traces(marker=dict(size=4, opacity=0.5))
    fig_subj = apply_chart_theme(fig_subj, height=400)
    fig_subj.update_layout(showlegend=False)
    st.plotly_chart(fig_subj, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

with row5_col2:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📊 Avg Engagement by Platform</div>', unsafe_allow_html=True)

    engagement_data = filtered_df.groupby("platform").agg(
        avg_likes=("likes", "mean"),
        avg_shares=("shares", "mean"),
        avg_comments=("comments", "mean"),
    ).reset_index()

    fig_eng = go.Figure()

    for metric, color, name in [
        ("avg_likes", "#FF6B6B", "❤️ Likes"),
        ("avg_shares", "#4ECDC4", "🔄 Shares"),
        ("avg_comments", "#45B7D1", "💬 Comments"),
    ]:
        fig_eng.add_trace(go.Bar(
            x=engagement_data["platform"],
            y=engagement_data[metric],
            name=name,
            marker_color=color,
            marker_line_width=0,
            opacity=0.9,
        ))

    fig_eng = apply_chart_theme(fig_eng, height=400)
    fig_eng.update_layout(
        barmode="group",
        bargap=0.25,
        bargroupgap=0.1,
        legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="left", x=0),
        xaxis=dict(title=""),
        yaxis=dict(title="Average Count"),
    )
    st.plotly_chart(fig_eng, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)


# ─── Row 6: Top Posts Table ─────────────────────────────────────────────────────

st.markdown('<div class="chart-container">', unsafe_allow_html=True)
st.markdown('<div class="chart-title">📝 Sample Posts — Most Positive & Most Negative</div>', unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🟢  Most Positive", "🔴  Most Negative"])

with tab1:
    top_positive = filtered_df.nlargest(10, "vader_compound")[
        ["platform", "username", "topic", "text", "vader_compound", "sentiment_score", "likes"]
    ].reset_index(drop=True)
    top_positive.index += 1
    top_positive.columns = ["Platform", "User", "Topic", "Post", "VADER Score", "Sentiment %", "Likes"]

    for _, row in top_positive.iterrows():
        st.markdown(f"""
        <div class="post-card">
            <div class="post-meta">
                <span class="badge badge-positive">Positive</span>
                <span>📱 {row['Platform']}</span>
                <span>👤 {row['User']}</span>
                <span>📂 {row['Topic']}</span>
                <span>Score: {row['VADER Score']:.3f}</span>
            </div>
            <div class="post-text">{row['Post']}</div>
            <div class="post-engagement">
                <span>❤️ {row['Likes']} likes</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    top_negative = filtered_df.nsmallest(10, "vader_compound")[
        ["platform", "username", "topic", "text", "vader_compound", "sentiment_score", "likes"]
    ].reset_index(drop=True)
    top_negative.index += 1
    top_negative.columns = ["Platform", "User", "Topic", "Post", "VADER Score", "Sentiment %", "Likes"]

    for _, row in top_negative.iterrows():
        st.markdown(f"""
        <div class="post-card">
            <div class="post-meta">
                <span class="badge badge-negative">Negative</span>
                <span>📱 {row['Platform']}</span>
                <span>👤 {row['User']}</span>
                <span>📂 {row['Topic']}</span>
                <span>Score: {row['VADER Score']:.3f}</span>
            </div>
            <div class="post-text">{row['Post']}</div>
            <div class="post-engagement">
                <span>❤️ {row['Likes']} likes</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)


# ─── Row 7: Detailed Analysis Table ────────────────────────────────────────────

st.markdown('<div class="chart-container">', unsafe_allow_html=True)
st.markdown('<div class="chart-title">🔍 Full Analysis Data Explorer</div>', unsafe_allow_html=True)

display_df = filtered_df[[
    "date", "platform", "username", "topic", "text",
    "sentiment_label", "sentiment_score", "vader_compound",
    "tb_polarity", "tb_subjectivity", "likes", "shares", "comments",
]].copy()

display_df.columns = [
    "Date", "Platform", "User", "Topic", "Post",
    "Sentiment", "Score", "VADER",
    "TextBlob", "Subjectivity", "Likes", "Shares", "Comments",
]

st.dataframe(
    display_df,
    use_container_width=True,
    height=400,
    column_config={
        "Date": st.column_config.DatetimeColumn("Date", format="MMM DD, YYYY HH:mm"),
        "Post": st.column_config.TextColumn("Post", width="large"),
        "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
        "VADER": st.column_config.NumberColumn("VADER", format="%.3f"),
        "TextBlob": st.column_config.NumberColumn("TextBlob", format="%.3f"),
        "Subjectivity": st.column_config.NumberColumn("Subjectivity", format="%.3f"),
    },
)

st.markdown('</div>', unsafe_allow_html=True)


# ─── Footer ─────────────────────────────────────────────────────────────────────

st.markdown("""
<div style="text-align: center; padding: 2rem 0 1rem 0; border-top: 1px solid rgba(255,255,255,0.06); margin-top: 2rem;">
    <p style="color: #555; font-size: 0.78rem; margin: 0;">
        📊 <strong>Social Pulse</strong> — Sentiment Analysis Dashboard<br>
        Built with Python · Streamlit · Plotly · VADER · TextBlob<br>
        <span style="color: #444;">Analyzing {total_posts} posts across {len(filtered_df['platform'].unique())} platforms</span>
    </p>
</div>
""", unsafe_allow_html=True)
