"""
Sentiment Analysis Engine for Social Media Dashboard.
Uses VADER (optimized for social media) and TextBlob for dual-engine analysis.
"""

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
import pandas as pd

# ─── NLTK Setup ─────────────────────────────────────────────────────────────────

def ensure_nltk_data():
    """Download required NLTK data if not already present."""
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


ensure_nltk_data()

# Initialize VADER
_sia = SentimentIntensityAnalyzer()


# ─── Core Analysis Functions ────────────────────────────────────────────────────

def analyze_vader(text: str) -> dict:
    """
    Analyze sentiment using VADER.

    Returns:
        dict with keys: compound, pos, neg, neu
        compound ranges from -1 (most negative) to +1 (most positive)
    """
    scores = _sia.polarity_scores(text)
    return {
        "vader_compound": scores["compound"],
        "vader_pos": scores["pos"],
        "vader_neg": scores["neg"],
        "vader_neu": scores["neu"],
    }


def analyze_textblob(text: str) -> dict:
    """
    Analyze sentiment using TextBlob.

    Returns:
        dict with keys: polarity (-1 to +1), subjectivity (0 to 1)
    """
    blob = TextBlob(text)
    return {
        "tb_polarity": blob.sentiment.polarity,
        "tb_subjectivity": blob.sentiment.subjectivity,
    }


def classify_sentiment(compound_score: float) -> str:
    """
    Classify sentiment based on VADER compound score.

    Thresholds:
        compound >= 0.05  → Positive
        compound <= -0.05 → Negative
        otherwise         → Neutral
    """
    if compound_score >= 0.05:
        return "Positive"
    elif compound_score <= -0.05:
        return "Negative"
    else:
        return "Neutral"


def get_sentiment_emoji(label: str) -> str:
    """Return an emoji for the sentiment label."""
    return {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}.get(label, "❓")


def get_sentiment_color(label: str) -> str:
    """Return a hex color for the sentiment label."""
    return {
        "Positive": "#00E396",
        "Negative": "#FF4560",
        "Neutral": "#FEB019",
    }.get(label, "#999999")


# ─── Batch Processing ──────────────────────────────────────────────────────────

def analyze_dataframe(df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
    """
    Run full sentiment analysis on an entire DataFrame.

    Adds columns:
        - vader_compound, vader_pos, vader_neg, vader_neu
        - tb_polarity, tb_subjectivity
        - sentiment_label (Positive / Negative / Neutral)
        - sentiment_score (normalized 0-100 from compound)

    Args:
        df: Input DataFrame with a text column.
        text_column: Name of the column containing text to analyze.

    Returns:
        DataFrame with sentiment columns added.
    """
    result = df.copy()

    # VADER analysis
    vader_results = result[text_column].apply(analyze_vader)
    vader_df = pd.DataFrame(vader_results.tolist(), index=result.index)
    result = pd.concat([result, vader_df], axis=1)

    # TextBlob analysis
    tb_results = result[text_column].apply(analyze_textblob)
    tb_df = pd.DataFrame(tb_results.tolist(), index=result.index)
    result = pd.concat([result, tb_df], axis=1)

    # Classification and normalized score
    result["sentiment_label"] = result["vader_compound"].apply(classify_sentiment)
    result["sentiment_score"] = ((result["vader_compound"] + 1) / 2 * 100).round(1)

    return result


if __name__ == "__main__":
    # Quick test
    test_texts = [
        "I absolutely love this new product! Best purchase ever! 🎉",
        "This is the worst experience I've ever had. Terrible service. 😡",
        "The meeting is scheduled for Tuesday at 3 PM in conference room B.",
        "Just okay, nothing special but not bad either 🤷",
    ]

    for text in test_texts:
        vader = analyze_vader(text)
        tb = analyze_textblob(text)
        label = classify_sentiment(vader["vader_compound"])
        emoji = get_sentiment_emoji(label)
        print(f"{emoji} [{label}] (VADER: {vader['vader_compound']:.3f}, TextBlob: {tb['tb_polarity']:.3f})")
        print(f"   → {text[:70]}...\n")
