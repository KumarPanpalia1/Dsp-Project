# 📊 Social Pulse — Social Media Sentiment Analysis Dashboard

A comprehensive, interactive Python dashboard for analyzing sentiment across social media platforms. Uses dual NLP engines (VADER + TextBlob) and features stunning interactive visualizations with a glassmorphism dark theme.

## 🚀 Features

- **Dual Sentiment Engine** — VADER (optimized for social media) + TextBlob for comprehensive analysis
- **10+ Interactive Charts** — Donut chart, area timeline, heatmap, scatter plots, box plots, word cloud, and more
- **Real-time Filtering** — Filter by platform, topic, date range, and sentiment class
- **KPI Dashboard** — Key metrics at a glance (total posts, avg sentiment, engagement)
- **Post Explorer** — View most positive/negative posts with full details
- **Data Table** — Full data explorer with sortable/filterable columns
- **Dark Glassmorphism UI** — Premium dark theme with neon accents and smooth animations

## 📦 Tech Stack

| Component | Technology |
|:---|:---|
| Dashboard | Streamlit |
| Visualization | Plotly + Matplotlib |
| Sentiment NLP | VADER (NLTK) + TextBlob |
| Data Processing | Pandas + NumPy |
| Word Cloud | WordCloud |

## 🛠️ Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run the dashboard
python -m streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

## 📁 Project Structure

```
dsp-Project/
├── app.py                  # Main Streamlit dashboard
├── sentiment_analyzer.py   # VADER + TextBlob analysis engine
├── data_generator.py       # Synthetic data generator (500+ posts)
├── utils.py                # Colors, themes, formatting helpers
├── requirements.txt        # Python dependencies
├── assets/
│   └── style.css           # Dark glassmorphism CSS theme
└── README.md
```

## 📊 Dashboard Sections

1. **KPI Cards** — Total posts, avg sentiment, positive/negative rate, engagement
2. **Sentiment Distribution** — Donut chart showing Positive/Negative/Neutral split
3. **Sentiment Trend** — Area chart tracking sentiment over time
4. **Platform Comparison** — Grouped bar chart comparing platforms
5. **Topic Ranking** — Horizontal bar chart ranking topics by sentiment
6. **Heatmap** — Platform × Topic sentiment matrix
7. **Word Cloud** — Most frequent terms with color coding
8. **Engagement Scatter** — Engagement vs Sentiment correlation
9. **VADER vs TextBlob** — Comparison of dual NLP engines
10. **Subjectivity Analysis** — Box plots per topic
11. **Top Posts** — Most positive and negative posts
12. **Data Explorer** — Full searchable data table
