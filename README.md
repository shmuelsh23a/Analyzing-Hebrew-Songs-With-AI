# Analyzing Hebrew Songs With AI

This repository contains the final project for the course **"Machine Learning" (55807)** in the MBA program at the **Hebrew University Business School**.

## Project Purpose

The primary goal of this project is to build an end-to-end data pipeline to analyze Hebrew song lyrics. This involves:
1. **Scraping** Hebrew song lyrics from online sources to build a comprehensive text dataset.
2. **Preprocessing** the text, focusing on the unique challenges of the Hebrew language (RTL encoding, morphology, etc.).
3. **Natural Language Processing (NLP)** tasks, including:
   - **Topic Modeling:** Clustering songs into themes using embedding models (e.g., `dicta-il/neodictabert-bilingual-embed`).
   - **Sentiment Analysis:** Scoring the emotional arc and mood of the songs.
   - **LLM-Based Analysis:** Utilizing Large Language Models to perform in-depth evaluations of themes, topics, and sentiments for comparison against traditional embedding-based approaches.

*Note: Due to copyright and intellectual property restrictions, the raw lyrics dataset (`raw_lyrics.csv`, `clean_lyrics.csv`, etc.) is NOT included in this repository. Only the analysis scripts, modeling results, generated dashboards, and song metadata are provided.*

## AI Coding Assistance Disclaimer

**This repository was uploaded exactly "as is" to serve as an authentic real-world example.** 

The code in this project was built heavily utilizing **AI coding assistants**. It is being shared publicly not only to present the findings of the Hebrew song analysis, but also to allow people to assess the effectiveness and capabilities of AI coding aids when used by individuals who do not possess formal software engineering or extensive coding backgrounds. 

All scripts, algorithms, error handling, and pipeline designs found here demonstrate how AI can bridge the gap in technical implementation for complex machine learning tasks.
