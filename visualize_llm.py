import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Tahoma', 'DejaVu Sans']

print("Loading LLM analysis dataset...")
try:
    df = pd.read_csv('llm_analysis_results.csv')
except FileNotFoundError:
    print("Error: llm_analysis_results.csv not found.")
    exit(1)

# Drop missing rows
df = df.dropna(subset=['llm_broad_topic', 'llm_sentiment'])

print("1. Generating LLM Sentiment Distribution...")
plt.figure(figsize=(8, 6))
sentiment_counts = df['llm_sentiment'].value_counts()
sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, hue=sentiment_counts.index, palette='coolwarm', legend=False)
plt.title("LLM Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Songs")
plt.tight_layout()
plt.savefig('viz_llm_sentiment.png', dpi=150)
plt.close()

print("2. Generating LLM Broad Topic Distribution...")
plt.figure(figsize=(14, 8))
topic_counts = df['llm_broad_topic'].value_counts().head(20)
sns.barplot(x=topic_counts.index, y=topic_counts.values, hue=topic_counts.index, palette='viridis', legend=False)
plt.title("Top 20 Broad Topics (LLM Analysis)")
plt.xlabel("Topic")
plt.ylabel("Number of Songs")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('viz_llm_topic.png', dpi=150)
plt.close()

print("3. Generating LLM Specific Themes (Top 20)...")
plt.figure(figsize=(14, 8))
theme_counts = df['llm_specific_theme'].value_counts().head(20)
sns.barplot(x=theme_counts.index, y=theme_counts.values, hue=theme_counts.index, palette='magma', legend=False)
plt.title("Top 20 Specific Themes (LLM Analysis)")
plt.xlabel("Theme")
plt.ylabel("Number of Songs")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('viz_llm_themes.png', dpi=150)
plt.close()

print("4. Generating Sentiment by Broad Topic...")
try:
    # Filter for top 15 topics to keep plot readable
    top_15_topics = topic_counts.head(15).index
    df_top_topics = df[df['llm_broad_topic'].isin(top_15_topics)]
    
    # Create crosstab
    crosstab = pd.crosstab(df_top_topics['llm_broad_topic'], df_top_topics['llm_sentiment'])
    
    # Sort topics by total count
    crosstab['total'] = crosstab.sum(axis=1)
    crosstab = crosstab.sort_values('total', ascending=False).drop('total', axis=1)

    # Plot
    crosstab.plot(kind='bar', stacked=True, figsize=(16, 8), colormap='coolwarm')
    plt.title("Sentiment across Top 15 Broad Topics")
    plt.xlabel("Topic Name")
    plt.ylabel("Number of Songs")
    plt.legend(title="Sentiment")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('viz_llm_sentiment_by_topic.png', dpi=150)
    plt.close()
except Exception as e:
    print(f"Could not generate sentiment by topic: {e}")

print("Generating LLM HTML Dashboard...")
html_content = f"""
<!DOCTYPE html>
<html>
<head>
<title>LLM Lyrics Analysis Dashboard</title>
<style>
  body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f8f9fa; color: #343a40; margin: 40px; }}
  h1 {{ text-align: center; color: #212529; font-weight: 300; margin-bottom: 10px; }}
  .subtitle {{ text-align: center; color: #6c757d; margin-bottom: 40px; }}
  .grid-container {{ display: grid; grid-template-columns: 1fr 1fr; gap: 30px; margin-top: 30px; max-width: 1400px; margin: 0 auto; }}
  .card {{ background: white; padding: 25px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); transition: transform 0.2s; }}
  .card:hover {{ transform: translateY(-5px); }}
  .card h2 {{ color: #495057; font-size: 1.25rem; margin-top: 0; border-bottom: 2px solid #e9ecef; padding-bottom: 10px; }}
  .card img {{ max-width: 100%; height: auto; border-radius: 4px; display: block; margin: 15px auto; }}
  .card p {{ color: #6c757d; font-size: 0.95rem; line-height: 1.5; }}
  .full-width {{ grid-column: 1 / -1; }}
</style>
</head>
<body>
  <h1>Gemini LLM Analysis Dashboard</h1>
  <p class="subtitle">Insights into Broad Topics, Specific Themes, and Sentiment of {len(df)} songs utilizing Google Generative AI.</p>
  
  <div class="grid-container">
    <div class="card full-width">
      <h2>Top 20 Broad Topics</h2>
      <img src="viz_llm_topic.png" alt="LLM Topic Distribution">
      <p>The primary high-level topics extracted by Gemini across all lyrics.</p>
    </div>
    
    <div class="card">
      <h2>Overall Sentiment</h2>
      <img src="viz_llm_sentiment.png" alt="LLM Sentiment Distribution">
      <p>The distribution of Positive, Negative, and Neutral sentiment assigned by the LLM.</p>
    </div>
    
    <div class="card">
      <h2>Sentiment Breakdown by Topic</h2>
      <img src="viz_llm_sentiment_by_topic.png" alt="Sentiment by Topic">
      <p>A stacked view showing how sentiment breaks down within the most common topics.</p>
    </div>
    
    <div class="card full-width">
      <h2>Top 20 Specific Themes</h2>
      <img src="viz_llm_themes.png" alt="LLM Specific Themes">
      <p>More granular thematic elements discovered in the lyrics.</p>
    </div>
  </div>

</body>
</html>
"""
with open("llm_dashboard.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("SUCCESS! Dashboard created at llm_dashboard.html")
