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
    ['🍎 App Store (iTunes)', '📱 Google Play', '✏️ Custom Text']
)

reviews_list = []

# ── 1. APP STORE (iTunes RSS — public JSON, no auth, no IP blocking) ──────────
if source == '🍎 App Store (iTunes)':
    st.markdown("""
**Enter an Apple App Store app ID or URL.**
> Example IDs: `324684580` (Spotify) · `544007664` (YouTube) · `389801252` (Instagram) · `310633997` (WhatsApp)
> Example URL: `https://apps.apple.com/us/app/spotify/id324684580`

💡 Find the ID in any App Store URL after `/id` — e.g. `.../id`**324684580**
""")
    itunes_input = st.text_input(":green[✳ App Store App ID or URL]", value="")
    num_reviews  = st.slider("Number of reviews to fetch", 5, 50, 20)
    country      = st.selectbox("Country store", ['us', 'gb', 'au', 'ca', 'in', 'de', 'fr', 'jp'], index=0)

    def extract_itunes_id(inp: str):
        m = re.search(r'/id(\d+)', inp)          # from full URL
        if m:
            return m.group(1)
        if inp.strip().isdigit():                 # plain numeric ID
            return inp.strip()
        return None

    def fetch_itunes_reviews(app_id: str, country: str = 'us', count: int = 20):
        """
        Uses Apple's public RSS JSON feed — no auth, no bot protection.
        Returns up to 500 reviews across pages (50 per page max).
        """
        reviews_out = []
        pages = min((count + 49) // 50, 10)      # each page has up to 50 reviews
        for page in range(1, pages + 1):
            url = (
                f"https://itunes.apple.com/{country}/rss/customerreviews"
                f"/page={page}/id={app_id}/sortby=mostrecent/json"
            )
            try:
                r = requests.get(url, timeout=10)
                r.raise_for_status()
                feed = r.json().get('feed', {})
                entries = feed.get('entry', [])
                # First entry is app metadata, not a review — skip if no 'content'
                for entry in entries:
                    content = entry.get('content', {})
                    if isinstance(content, dict):
                        text = content.get('label', '').strip()
                        if text:
                            reviews_out.append(text)
            except requests.exceptions.HTTPError as e:
                # 400 means no more pages — normal, just stop
                if r.status_code == 400:
                    break
                st.error(f"App Store error (page {page}): {e}")
                break
            except Exception as e:
                st.error(f"App Store error: {e}")
                break
            if len(reviews_out) >= count:
                break
        return reviews_out[:count]

    app_id = extract_itunes_id(itunes_input) if itunes_input.strip() else None

    if app_id and st.button('⚙️ Start Analyzing'):
        with st.spinner("Fetching App Store reviews… 🍎"):
            reviews_list = fetch_itunes_reviews(app_id, country, num_reviews)
        if not reviews_list:
            st.warning("⚠ No reviews found. The App ID may be wrong, or no reviews exist for this country store.")
    elif itunes_input.strip() and not app_id:
        st.warning("⚠ Could not find a valid App Store ID in that input.")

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
