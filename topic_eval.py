import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import sys

sys.stdout.reconfigure(encoding='utf-8')

print("Loading data...")
df = pd.read_csv('lyrics_analyzed_full.csv')

# Filter out empty lyrics just in case
df = df.dropna(subset=['lyrics'])

print("\n--- Topic Summaries ---")
for topic_id in sorted(df['Topic'].unique()):
    topic_df = df[df['Topic'] == topic_id]
    
    # Get top words using TF-IDF for this topic vs all others
    # We'll just do a simple term frequency for this specific topic to see what words are common
    
    # A quick way to find distinguishing words is TF-IDF on the grouped documents
    pass

# A better way is to group by topic, join all lyrics, and run TF-IDF on the 20 "mega-documents"
grouped = df.groupby('Topic')['lyrics'].apply(lambda x: ' '.join(x)).reset_index()

# Load Stopwords
hebrew_stopwords = []
try:
    with open('stopwords_he.txt', 'r', encoding='utf-8') as f:
        hebrew_stopwords = [line.strip() for line in f if line.strip()]
except Exception:
    pass
hebrew_stopwords.extend(['פזמון', 'בית', 'x2', 'x3', 'x4', 'intro', 'outro', 'או', 'של', 'על', 'עם', 'גם', 'זה', 'כי', 'היה', 'רק', 'אבל'])

vectorizer = TfidfVectorizer(max_df=0.9, min_df=2, stop_words=hebrew_stopwords, max_features=10000)
tfidf_matrix = vectorizer.fit_transform(grouped['lyrics'])
feature_names = vectorizer.get_feature_names_out()

for idx, row in grouped.iterrows():
    topic_id = row['Topic']
    topic_df = df[df['Topic'] == topic_id]
    
    # Get top TF-IDF words for this topic
    row_data = tfidf_matrix.getrow(idx).toarray()[0]
    top_indices = row_data.argsort()[-10:][::-1]
    top_words = [feature_names[i] for i in top_indices]
    
    # Get 3 representative song titles
    sample_titles = topic_df['title'].sample(min(3, len(topic_df)), random_state=42).tolist()
    
    print(f"\nTopic {topic_id} ({len(topic_df)} songs):")
    print(f"  Top Words: {', '.join(top_words)}")
    print(f"  Sample Songs: {', '.join(sample_titles)}")

