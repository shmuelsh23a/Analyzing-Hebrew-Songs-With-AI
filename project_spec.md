# Project Specification: Hebrew Lyrics Analysis Pipeline

## 1. Project Overview
The goal is to scrape Hebrew song lyrics from a specific target website, build a text dataset, and perform Natural Language Processing (NLP) tasks including **Topic Modeling** and **Sentiment Analysis**.

**Target Website:** [https://shironet.mako.co.il/html/indexes/performers/]
**Primary Language:** Hebrew (requires strict UTF-8 handling).

## 2. Tech Stack & Libraries
* **Language:** Python 3.10+
* **Scraping:** `requests` + `BeautifulSoup4` (or `Selenium` only if dynamic content requires it).
* **Data Handling:** `pandas` (for CSV manipulation).
* * **Embeddings:** `sentence-transformers` using model: `dicta-il/neodictabert-bilingual-embed`.
    * **CRITICAL:** You must initialize the model with `trust_remote_code=True` (e.g., `SentenceTransformer("dicta-il/neodictabert-bilingual-embed", trust_remote_code=True)`)..
* **Topic Modeling:** `BERTopic` or `scikit-learn` (NMF/LDA).
* **Visualization:** `matplotlib` / `seaborn` (ensure Hebrew font support).

## 3. Data Pipeline Steps

### Phase A: Acquisition (The Scraper)
* **Logic:**
    1.  Iterate through a list of artists on the page.
    2.  Extract links to individual song pages.
    3.  Extract: `Singer Name`, `Writer Name`, `Song Title`, `Lyrics` (if available).
* **Constraints & Ethics:**
    * **Politeness:** Must include `time.sleep(random.uniform(2, 5))` between requests to minimize server load.
    * **Identification:** Use a custom header: `headers = {'User-Agent': 'StudentResearchBot/1.0 (Educational Use)'}`.
    * **Robots.txt:** Script should check `url + "/robots.txt"` before starting and warn if scraping is disallowed.
    * **Privacy:** Do not republish the raw `csv` data publicly; store it locally only.
    * **Error Handling:** If a song fails, log it and continue. Do not crash the script.
    * **Error Backoff:** If HTTP 429 (Too Many Requests) or 403 (Forbidden) is received, the script must stop immediately for 60 seconds before retrying or exiting.
    * **Output:** Save incrementally to `raw_lyrics.csv`.

### Phase B: Preprocessing (Crucial for Hebrew)
* **Encoding:** FORCE `encoding='utf-8-sig'` for all CSV reads/writes to prevent Excel/Windows encoding issues.
* **Cleaning Functions:**
    * Remove HTML tags (`<br>`, `<div>`).
    * Remove non-Hebrew metadata (often found at the bottom of lyric pages, e.g., "Submitted by...").
    **Slash Handling:** Replace all forward slashes (`/`) with a newline character (`\n`) or a space to restore natural text flow. Ensure no double spaces remain.
    * *Decision:* Keep standard punctuation for sentiment analysis, but strip for topic modeling if necessary.

### Phase C: Analysis
1.  **Embeddings:** Generate vector embeddings for the lyrics using a multilingual transformer.
2.  **Topic Modeling:** Cluster the songs into themes (e.g., "Love/Heartbreak", "War/Conflict", "Nature").
3.  **Sentiment Analysis:** Score the "mood" of each song (Positive/Negative/Neutral) to visualize the emotional arc of the dataset.

## 4. Execution Strategy
* **Step 1:** Write `scrape.py` to fetch a *single* page and print output to console to verify Hebrew text integrity.
* **Step 2:** Scale `scrape.py` to fetch N pages and save to CSV.
* **Step 3:** Create `analysis.ipynb` to load data and run the NLP pipeline.

## 5. Success Metrics
* A CSV file with at least 80% of Hebrew songs on the website.
* A Topic Model visualization showing distinct clusters.
* Clean Hebrew text without "Mojibake" (garbled characters).