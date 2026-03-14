import pandas as pd
import numpy as np

CLEAN_LYRICS_FILE = 'clean_lyrics.csv'
IDS_FILE = 'embedding_ids.csv'

print("Loading base datasets...")
df_clean = pd.read_csv(CLEAN_LYRICS_FILE)
df_ids = pd.read_csv(IDS_FILE)

df_clean['song_id'] = df_ids['song_id']
df_merged = pd.merge(df_ids, df_clean, on='song_id', how='left')
df_valid = df_merged.dropna(subset=['lyrics']).copy()

print(f"Base data loaded for {len(df_valid)} valid songs.")

print("Loading checkpoints...")
df_topics = pd.read_csv('checkpoint_topics.csv')
df_sent = pd.read_csv('checkpoint_sentiment.csv')
df_ner = pd.read_csv('checkpoint_ner.csv')

print("Merging...")
df_final = pd.merge(df_valid, df_topics, on='song_id', how='left')
df_final = pd.merge(df_final, df_sent, on='song_id', how='left')
df_final = pd.merge(df_final, df_ner, on='song_id', how='left')

def calculate_ttr(text):
    words = str(text).split()
    if len(words) == 0: return 0
    return len(set(words)) / len(words)

df_final['Lexical_Richness_TTR'] = df_final['lyrics'].apply(calculate_ttr)
df_final['Word_Count'] = df_final['lyrics'].apply(lambda x: len(str(x).split()))

output_file = 'lyrics_analyzed_full.csv'
df_final.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\nSUCCESS! Saved fully merged dataset to {output_file}")
print(df_final.head(3))
