# Sentiment Analysis WebApp 🚀

Analyze reviews from **Steam**, **Google Play**, or your own **custom text** using a multilingual BERT model.

> Uses [`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment) from HuggingFace — model is fetched at runtime, no large files in this repo.

### 🌐 Live App
**https://setthuhan-dev-reviews-sentimentanalysis-webapp-analyze-nfh8q4.streamlit.app/**

---

## Review Sources

| Source | How to use |
|--------|-----------|
| 🎮 **Steam** | Enter a Steam App ID (e.g. `570`) or full store URL |
| 📱 **Google Play** | Enter a package name (e.g. `com.spotify.music`) or Play Store URL |
| ✏️ **Custom Text** | Paste any reviews, one per line — great for demos |

## Features
- ⭐ 1–5 star sentiment scoring per review
- 📊 Histogram of sentiment distribution
- 🦉 Word Cloud of top-rated reviews
- 📈 Summary metrics (avg rating, positive/negative counts)
- 📝 Full sortable review table

## In-App Preview

### Histogram Chart
![Screenshot (25)](https://user-images.githubusercontent.com/113447169/212685345-221bcb79-7de7-4c27-a822-7e7a800c3340.png)

### WordCloud
![Screenshot (26)](https://user-images.githubusercontent.com/113447169/212685440-b85c4c05-37b8-4658-8652-cf0bbaafbe6f.png)
