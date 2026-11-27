from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import requests
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
from google_play_scraper import reviews as gp_reviews, Sort

pd.set_option('display.max_colwidth', 0)

st.title("Sentiment Analysis on Reviews 🚀")
st.markdown("Powered by [`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment) · Supports ⭐1–5 star ratings")

# ── Model ────────────────────────────────────────────────────────────────────
HF_MODEL_ID = 'nlptown/bert-base-multilingual-uncased-sentiment'

@st.cache_resource(show_spinner="Loading model from HuggingFace… ⏳")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID)
    return tokenizer, model

tokenizer, model = load_model()

# ── Source selection ──────────────────────────────────────────────────────────
source = st.selectbox(
    ":green[✳ Choose a review source]",
    ['🎮 Steam', '📱 Google Play', '✏️ Custom Text']
)

reviews_list = []

# ── 1. STEAM ──────────────────────────────────────────────────────────────────
if source == '🎮 Steam':
    st.markdown("""
**Enter a Steam App ID or store URL.**
> Example IDs: `570` (Dota 2) · `730` (CS2) · `413150` (Stardew Valley) · `1091500` (Cyberpunk 2077)
> Example URL: `https://store.steampowered.com/app/570/Dota_2/`
""")
    steam_input = st.text_input(":green[✳ Steam App ID or URL]", value="")
    num_reviews = st.slider("Number of reviews to fetch", 5, 100, 20)

    def extract_steam_id(inp: str):
        # Extract from full store URL
        m = re.search(r'store\.steampowered\.com/app/(\d+)', inp)
        if m:
            return m.group(1)
        # Plain numeric ID
        if inp.strip().isdigit():
            return inp.strip()
        return None

    def fetch_steam_reviews(app_id: str, count: int = 20):
        url = f"https://store.steampowered.com/appreviews/{app_id}"
        params = {
            'json': 1,
            'num_per_page': min(count, 100),
            'language': 'english',
            'review_type': 'all',
            'purchase_type': 'all',
            'filter': 'recent',
        }
        # Steam blocks requests without a browser-like User-Agent
        headers = {
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/125.0.0.0 Safari/537.36'
            ),
            'Accept-Language': 'en-US,en;q=0.9',
        }
        try:
            r = requests.get(url, params=params, headers=headers, timeout=15)
            r.raise_for_status()
            if not r.text.strip():
                st.error("Steam returned an empty response. The app ID may be invalid or region-blocked.")
                return []
            data = r.json()
            if data.get('success') == 1:
                return [rev['review'] for rev in data.get('reviews', []) if rev.get('review')]
            else:
                st.error(f"Steam API returned success=0. Check the App ID.")
        except requests.exceptions.HTTPError as e:
            st.error(f"Steam HTTP error {r.status_code}: {e}")
        except requests.exceptions.JSONDecodeError:
            st.error("Steam returned unexpected content (not JSON). The App ID may be invalid.")
        except Exception as e:
            st.error(f"Steam API error: {e}")
        return []

    app_id = extract_steam_id(steam_input) if steam_input.strip() else None

    if app_id and st.button('⚙️ Start Analyzing'):
        with st.spinner("Fetching Steam reviews… 🎮"):
            reviews_list = fetch_steam_reviews(app_id, num_reviews)
        if not reviews_list:
            st.warning("⚠ No reviews found. Check the App ID and try again.")
    elif steam_input.strip() and not app_id:
        st.warning("⚠ Could not find a valid Steam App ID in that input.")

# ── 2. GOOGLE PLAY ───────────────────────────────────────────────────────────
elif source == '📱 Google Play':
    st.markdown("""
**Enter a Google Play app package name (App ID).**
> Examples: `com.spotify.music` · `com.google.android.youtube` · `com.whatsapp` · `com.instagram.android`
> Find it in the Play Store URL: `play.google.com/store/apps/details?id=`**com.example.app**
""")
    gplay_input = st.text_input(":green[✳ Google Play App ID]", value="")
    num_reviews = st.slider("Number of reviews to fetch", 5, 100, 20)

    def extract_gplay_id(inp: str):
        # Extract from full Play Store URL
        m = re.search(r'id=([a-zA-Z0-9._]+)', inp)
        if m:
            return m.group(1)
        # Plain package name pattern: com.example.app
        if re.match(r'^[a-zA-Z][a-zA-Z0-9_]*(\.[a-zA-Z][a-zA-Z0-9_]*)+$', inp.strip()):
            return inp.strip()
        return None

    def fetch_gplay_reviews(app_id: str, count: int = 20):
        try:
            result, _ = gp_reviews(
                app_id,
                lang='en',
                country='us',
                sort=Sort.MOST_RELEVANT,
                count=count,
            )
            return [r['content'] for r in result if r.get('content')]
        except Exception as e:
            st.error(f"Google Play error: {e}")
            return []

    pkg_id = extract_gplay_id(gplay_input) if gplay_input.strip() else None

    if pkg_id and st.button('⚙️ Start Analyzing'):
        with st.spinner("Fetching Google Play reviews… 📱"):
            reviews_list = fetch_gplay_reviews(pkg_id, num_reviews)
        if not reviews_list:
            st.warning("⚠ No reviews found. Check the App ID and try again.")
    elif gplay_input.strip() and not pkg_id:
        st.warning("⚠ That doesn't look like a valid Google Play App ID (e.g. `com.spotify.music`).")

# ── 3. CUSTOM TEXT ────────────────────────────────────────────────────────────
elif source == '✏️ Custom Text':
    st.markdown("""
**Paste your own reviews — one review per line.**  
Great for testing or demoing with any dataset you have.
""")
    sample = (
        "Absolutely love this product, it changed my life!\n"
        "Terrible experience, would not recommend to anyone.\n"
        "It's okay, nothing special but gets the job done.\n"
        "Best purchase I've made this year. Highly recommend!\n"
        "Very disappointed, broke after two days of use."
    )
    custom_text = st.text_area(":green[✳ Paste reviews here (one per line)]",
                               height=220, placeholder=sample)

    if st.button('⚙️ Start Analyzing'):
        reviews_list = [line.strip() for line in custom_text.splitlines() if line.strip()]
        if not reviews_list:
            st.warning("⚠ No reviews found. Please enter at least one review.")

# ── Sentiment scoring ─────────────────────────────────────────────────────────
def sentiment_score(review: str) -> int:
    tokens = tokenizer.encode(review[:512], return_tensors='pt')
    with torch.no_grad():
        result = model(tokens)
    return int(torch.argmax(result.logits)) + 1   # 1–5 stars


# ── Results ───────────────────────────────────────────────────────────────────
if reviews_list:
    with st.spinner("Analyzing sentiments… 🔎"):
        df = pd.DataFrame(reviews_list, columns=['Reviews'])
        df['Sentiments'] = df['Reviews'].apply(lambda x: sentiment_score(x))
        df = df.drop_duplicates()

    # ── Histogram ──
    st.write("")
    st.subheader("📊 Histogram of Reviews and Sentiments")
    st.write("▶ :green[Bars show how many reviews fall into each star rating]")
    fig = px.histogram(df, x="Sentiments", color="Sentiments",
                       nbins=5, template="plotly_dark",
                       labels={"Sentiments": "Stars"},
                       color_discrete_sequence=px.colors.sequential.Plasma_r)
    fig.update_xaxes(tickvals=[1, 2, 3, 4, 5],
                     ticktext=["⭐ 1", "⭐ 2", "⭐ 3", "⭐ 4", "⭐ 5"])
    st.plotly_chart(fig, use_container_width=True)

    # ── WordCloud of best reviews ──
    best = df[df['Sentiments'] == df['Sentiments'].max()]['Reviews']
    if not best.empty:
        st.write("")
        st.subheader(f"🦉 Words in {df['Sentiments'].max()}⭐ Reviews")
        stopwords = set(STOPWORDS)
        wc = WordCloud(width=1200, height=500, background_color="black",
                       max_words=200, stopwords=stopwords)
        wc.generate(" ".join(best.tolist()))
        fig_wc, ax = plt.subplots(figsize=(14, 6), facecolor='k')
        ax.imshow(wc, interpolation='bilinear')
        ax.axis("off")
        plt.tight_layout(pad=0)
        st.pyplot(fig_wc)

    # ── Sentiment summary metrics ──
    st.write("")
    st.subheader("📈 Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Reviews", len(df))
    col2.metric("Average Rating", f"{df['Sentiments'].mean():.2f} ⭐")
    col3.metric("Positive (4–5 ⭐)", int((df['Sentiments'] >= 4).sum()))
    col4.metric("Negative (1–2 ⭐)", int((df['Sentiments'] <= 2).sum()))

    # ── Full table ──
    st.write("")
    st.subheader("📝 Reviews Table")
    display_df = df.copy()
    display_df['Sentiments'] = display_df['Sentiments'].apply(
        lambda x: f"{'⭐' * x} ({x} star{'s' if x > 1 else ''})"
    )
    st.dataframe(display_df, use_container_width=True)
