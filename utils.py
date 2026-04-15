"""
Utility functions, color palettes, and chart theme configuration
for the Social Media Sentiment Analysis Dashboard.
"""

import plotly.graph_objects as go
import plotly.io as pio


# ─── Color Palettes ─────────────────────────────────────────────────────────────

# Sentiment colors
SENTIMENT_COLORS = {
    "Positive": "#00E396",
    "Negative": "#FF4560",
    "Neutral": "#FEB019",
}

# Platform colors
PLATFORM_COLORS = {
    "Twitter": "#1DA1F2",
    "Instagram": "#E1306C",
    "Reddit": "#FF5700",
    "Facebook": "#4267B2",
}

# Topic colors
TOPIC_COLORS = {
    "Technology": "#7C4DFF",
    "Politics": "#FF6D00",
    "Entertainment": "#00BFA5",
    "Sports": "#2979FF",
    "Health": "#F50057",
}

# Gradient palettes for charts
NEON_GRADIENT = ["#7C4DFF", "#448AFF", "#00BCD4", "#00E676", "#FFEA00", "#FF6D00", "#F50057"]
COOL_GRADIENT = ["#4158D0", "#C850C0", "#FFCC70"]
DARK_GRADIENT = ["#0f0c29", "#302b63", "#24243e"]

# Chart accent colors
ACCENT_PRIMARY = "#7C4DFF"
ACCENT_SECONDARY = "#448AFF"
ACCENT_TERTIARY = "#00BCD4"
BACKGROUND_DARK = "#0E1117"
CARD_DARK = "rgba(17, 25, 40, 0.75)"
TEXT_PRIMARY = "#FAFAFA"
TEXT_SECONDARY = "#B0B0B0"


# ─── Plotly Theme ───────────────────────────────────────────────────────────────

PLOTLY_LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color=TEXT_PRIMARY, size=13),
    margin=dict(l=40, r=20, t=50, b=40),
    hoverlabel=dict(
        bgcolor="rgba(17, 25, 40, 0.95)",
        font_size=13,
        font_family="Inter, sans-serif",
        font_color=TEXT_PRIMARY,
        bordercolor="rgba(124, 77, 255, 0.3)",
    ),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        font=dict(size=12, color=TEXT_SECONDARY),
        orientation="h",
        yanchor="bottom",
        y=-0.25,
        xanchor="center",
        x=0.5,
    ),
    xaxis=dict(
        showgrid=True,
        gridwidth=1,
        gridcolor="rgba(255,255,255,0.06)",
        zeroline=False,
        color=TEXT_SECONDARY,
    ),
    yaxis=dict(
        showgrid=True,
        gridwidth=1,
        gridcolor="rgba(255,255,255,0.06)",
        zeroline=False,
        color=TEXT_SECONDARY,
    ),
)


def apply_chart_theme(fig: go.Figure, title: str = "", height: int = 400) -> go.Figure:
    """Apply the dashboard dark theme to a Plotly figure."""
    fig.update_layout(
        **PLOTLY_LAYOUT_DEFAULTS,
        title=dict(
            text=title,
            font=dict(size=16, color=TEXT_PRIMARY),
            x=0.02,
            xanchor="left",
        ),
        height=height,
    )
    return fig


# ─── Formatting Helpers ─────────────────────────────────────────────────────────

def format_number(n: int) -> str:
    """Format a number with K/M suffixes."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def format_percent(value: float, total: float) -> str:
    """Format a value as a percentage of total."""
    if total == 0:
        return "0%"
    return f"{(value / total * 100):.1f}%"


def sentiment_score_to_label(score: float) -> str:
    """Convert a 0-100 sentiment score to a descriptive label."""
    if score >= 75:
        return "Very Positive"
    elif score >= 55:
        return "Positive"
    elif score >= 45:
        return "Neutral"
    elif score >= 25:
        return "Negative"
    else:
        return "Very Negative"


def get_trend_indicator(current: float, previous: float) -> tuple:
    """
    Returns (arrow, color, change_percent) for trend display.
    """
    if previous == 0:
        return ("→", TEXT_SECONDARY, 0.0)

    change = ((current - previous) / abs(previous)) * 100

    if change > 1:
        return ("↑", SENTIMENT_COLORS["Positive"], round(change, 1))
    elif change < -1:
        return ("↓", SENTIMENT_COLORS["Negative"], round(change, 1))
    else:
        return ("→", SENTIMENT_COLORS["Neutral"], round(change, 1))
