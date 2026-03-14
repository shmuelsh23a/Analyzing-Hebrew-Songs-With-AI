import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ast
import os
import sys
from collections import Counter

# Removed bidi and arabic_reshaper as per user request (relying on English labels)

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Tahoma', 'DejaVu Sans']

print("Loading dataset...")
df = pd.read_csv('lyrics_analyzed_full.csv')

print("1. Generating Sentiment Distribution...")
plt.figure(figsize=(8, 6))
sentiment_counts = df['Sentiment_Label'].value_counts()
sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, palette='viridis')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig('viz_sentiment_distribution.png', dpi=150)
plt.close()

print("2. Generating Topic Distribution...")
plt.figure(figsize=(16, 8))
# Use the new Topic_1_Name column
topic_counts = df['Topic_1_Name'].value_counts().head(20)

# Extract just the English part inside the parentheses for the labels
topic_counts.index = [str(x).split('(')[-1].replace(')', '').strip() if '(' in str(x) else str(x) for x in topic_counts.index]

sns.barplot(x=topic_counts.index, y=topic_counts.values, color='steelblue', order=topic_counts.index)
plt.title("Song Count per Topic")
plt.xlabel("Topic Name")
plt.ylabel("Number of Songs")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('viz_topic_distribution.png', dpi=150)
plt.close()

print("3. Generating Top Locations Mentioned...")
all_locations = []
# Filter out empty or NaN locations
valid_locs = df['Locations_Mentioned'].dropna()
for loc_list in valid_locs:
    try:
        # Some are stored as string lists, some are comma separated
        if isinstance(loc_list, str):
            if loc_list.startswith('['):
                locs = ast.literal_eval(loc_list)
            else:
                locs = [x.strip() for x in loc_list.split(',')]
            all_locations.extend(locs)
    except:
        pass

if all_locations:
    # Remove empty strings
    all_locations = [loc for loc in all_locations if loc and len(loc) > 1]
    loc_counts = Counter(all_locations).most_common(15)
    loc_labels = [str(x[0]) for x in loc_counts] # Removed clean_hebrew
    loc_values = [x[1] for x in loc_counts]

    plt.figure(figsize=(10, 8))
    sns.barplot(x=loc_values, y=loc_labels, palette='magma')
    plt.title("Top 15 Locations Mentioned")
    plt.xlabel("Number of Mentions")
    plt.ylabel("Location")
    plt.tight_layout()
    plt.savefig('viz_top_locations.png', dpi=150)
    plt.close()

print("4. Generating Lexical Richness (TTR) Distribution...")
if 'Lexical_Richness_TTR' in df.columns:
    plt.figure(figsize=(8, 6))
    sns.histplot(df['Lexical_Richness_TTR'].dropna(), bins=50, kde=True, color='purple')
    plt.title("Lexical Richness (Type-Token Ratio)")
    plt.xlabel("TTR (Unique Words / Total Words)")
    plt.ylabel("Number of Songs")
    plt.tight_layout()
    plt.savefig('viz_lexical_richness.png', dpi=150)
    plt.close()

print("5. Generating Sentiment by Topic...")
try:
    crosstab = pd.crosstab(df['Topic_1_Name'], df['Sentiment_Label'])
    # Get top 15 topics by volume
    top15_topics = df['Topic_1_Name'].value_counts().head(15).index
    crosstab_top = crosstab.loc[top15_topics]
    crosstab_top.index = [str(x).split('(')[-1].replace(')', '').strip() if '(' in str(x) else str(x) for x in crosstab_top.index]
    
    crosstab_top.plot(kind='bar', stacked=True, figsize=(16, 8), colormap='viridis')
    plt.title("Sentiment across Top 15 Topics")
    plt.xlabel("Topic Name")
    plt.ylabel("Number of Songs")
    plt.legend(title="Sentiment")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('viz_sentiment_by_topic.png', dpi=150)
    plt.close()
except Exception as e:
    print(f"Could not generate sentiment by topic: {e}")

print("Generating HTML Dashboard...")
html_content = """
<!DOCTYPE html>
<html>
<head>
<title>Hebrew Lyrics Analysis Dashboard</title>
<style>
  body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f8f9fa; color: #343a40; margin: 40px; }
  h1 { text-align: center; color: #212529; font-weight: 300; margin-bottom: 10px; }
  .subtitle { text-align: center; color: #6c757d; margin-bottom: 40px; }
  .grid-container { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; margin-top: 30px; max-width: 1400px; margin: 0 auto; }
  .card { background: white; padding: 25px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); transition: transform 0.2s; }
  .card:hover { transform: translateY(-5px); }
  .card h2 { color: #495057; font-size: 1.25rem; margin-top: 0; border-bottom: 2px solid #e9ecef; padding-bottom: 10px; }
  .card img { max-width: 100%; height: auto; border-radius: 4px; display: block; margin: 15px auto; }
  .card p { color: #6c757d; font-size: 0.95rem; line-height: 1.5; }
  .full-width { grid-column: 1 / -1; }
  
  /* Link back to the interactive topics */
  .interactive-link { display: block; text-align: center; margin: 40px auto; padding: 15px 30px; background-color: #0d6efd; color: white; text-decoration: none; border-radius: 50px; width: fit-content; font-weight: bold; transition: background-color 0.2s; }
  .interactive-link:hover { background-color: #0b5ed7; }
</style>
</head>
<body>
  <h1>NLP Analysis Dashboard</h1>
  <p class="subtitle">Comprehensive overview of 53,000+ Hebrew Songs: Topics, Sentiment, Lexical Richness, and Entities.</p>
  
  <div class="grid-container">
    <div class="card full-width">
      <h2>Top 20 Semantic Topics (KeyBERT)</h2>
      <img src="viz_topic_distribution.png" alt="Topic Distribution">
      <p>The distribution of songs across the distinct semantic clusters formed by the DictaBERT embeddings.</p>
    </div>
    
    <div class="card">
      <h2>Sentiment Distribution</h2>
      <img src="viz_sentiment_distribution.png" alt="Sentiment Distribution">
      <p>Overall breakdown of song moods across the entire dataset. Assessed using the dictabert-sentiment model.</p>
    </div>
    
    <div class="card">
      <h2>Sentiment Breakdown by Topic</h2>
      <img src="viz_sentiment_by_topic.png" alt="Sentiment by Topic">
      <p>Displays which specific thematic clusters lean positive, negative, or neutral in tone.</p>
    </div>
    
    <div class="card">
      <h2>Most Mentioned Locations (NER)</h2>
      <img src="viz_top_locations.png" alt="Top Locations">
      <p>Geographical entities most frequently referenced in the lyrics, extracted via dictabert-ner.</p>
    </div>
    
    <div class="card">
      <h2>Lexical Richness (Vocabulary Complexity)</h2>
      <img src="viz_lexical_richness.png" alt="Lexical Richness">
      <p>Distribution of the Type-Token Ratio (TTR). A higher score indicates a wider variety of unique vocabulary used relative to the total word count.</p>
    </div>
  </div>

  <a href="topics_visualization_kmeans.html" class="interactive-link">Launch Interactive 2D Topic Explorer (HTML)</a>

</body>
</html>
"""
with open("analysis_dashboard.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("SUCCESS! Dashboard created at analysis_dashboard.html")
