import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Tahoma', 'DejaVu Sans']

print("Loading dataset...")
try:
    df = pd.read_csv('lyrics_analyzed_full.csv')
except FileNotFoundError:
    print("Error: lyrics_analyzed_full.csv not found.")
    exit(1)

# Ensure the zero-shot topic column exists
if 'Embedding_ZeroShot_Topic' not in df.columns:
    print("Error: Embedding_ZeroShot_Topic column not found in dataset. Please run zeroshot_embeddings.py first.")
    exit(1)

# Drop missing or Unknown rows for cleaner visualization
df_valid = df[df['Embedding_ZeroShot_Topic'] != 'Unknown']

print("1. Generating Embedding Zero-Shot Topic Distribution...")
plt.figure(figsize=(14, 8))
topic_counts = df_valid['Embedding_ZeroShot_Topic'].value_counts()

# Create a vertical bar chart
sns.barplot(x=topic_counts.index, y=topic_counts.values, hue=topic_counts.index, palette='crest', legend=False)
plt.title("Topic Distribution (Zero-Shot Embedding Mathematical Assignments)", size=16)
plt.xlabel("Topic", size=14)
plt.ylabel("Number of Songs", size=14)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('viz_embedding_only_topic.png', dpi=150)
plt.close()

print("2. Generating Embeddings HTML Dashboard...")
html_content = f"""
<!DOCTYPE html>
<html>
<head>
<title>Embedding Analysis Dashboard</title>
<style>
  body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f8f9fa; color: #343a40; margin: 40px; }}
  h1 {{ text-align: center; color: #212529; font-weight: 300; margin-bottom: 10px; }}
  .subtitle {{ text-align: center; color: #6c757d; margin-bottom: 40px; }}
  .container {{ max-width: 1000px; margin: 0 auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); }}
  img {{ max-width: 100%; height: auto; border-radius: 4px; display: block; margin: 20px auto; border: 1px solid #dee2e6; }}
  h2 {{ color: #495057; font-size: 1.5rem; margin-top: 20px; border-bottom: 2px solid #e9ecef; padding-bottom: 10px; }}
  .explanation {{ color: #495057; font-size: 1rem; line-height: 1.6; padding: 10px 20px; background-color: #e9ecef; border-left: 4px solid #198754; border-radius: 0 4px 4px 0; margin-bottom: 30px; }}
</style>
</head>
<body>
  <h1>DictaBERT Embeddings Dashboard</h1>
  <p class="subtitle">Zero-Shot Mathematical Topic Assignments representing {len(df_valid)} songs.</p>
  
  <div class="container">
    <h2>Embedding-Only Topic Distribution</h2>
    <div class="explanation">
        <p>This graph isolates the results from the pure mathematically-driven DictaBERT Embeddings model. It shows how the equations independently distributed the song corpus across the 20 target categories, without any LLM influence.</p>
    </div>
    <img src="viz_embedding_only_topic.png" alt="Embedding Topic Distribution">
  </div>
</body>
</html>
"""
with open("embeddings_dashboard.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("SUCCESS! Dashboard created at embeddings_dashboard.html")
