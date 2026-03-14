import pandas as pd
import numpy as np
import os
import sys
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

sys.stdout.reconfigure(encoding='utf-8')

print("Loading dataset and song embeddings...")
df = pd.read_csv('lyrics_analyzed_full.csv')
df_ids = pd.read_csv('embedding_ids.csv')
embeddings = np.load('embeddings.npy')

print(f"Dataset shape: {df.shape}")
print(f"Embeddings shape: {embeddings.shape}")

# Create a mapping from song_id to index in the embeddings array
id_to_idx = {row['song_id']: i for i, row in df_ids.iterrows()}

# The EXACT 20 topics used by the Gemini LLM
BROAD_TOPICS = [
    "Love & Romance", "Breakup & Heartbreak", "Friendship", "Betrayal & Infidelity",
    "Pain & Emotional Suffering", "Nostalgia & Growing Up", "Parents & Family",
    "Mortality, Bereavement & Memorial", "Anger & Rebellion", "Substance Use & Alcohol",
    "Aspirations & Dreams", "Resilience & Empowerment", "Wealth, Fame & Materialism",
    "Partying & Escapism", "Politics & Social Commentary", "Religion & Faith",
    "Sexuality & Desire", "War & Battle", "Patriotic Songs", "Holidays & Shabbat"
]

print("\nLoading DictaBERT Embedding Model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# We must use the exact same embedding model used to create embeddings.npy
model = SentenceTransformer("dicta-il/neodictabert-bilingual-embed", trust_remote_code=True, device=device)

print("Embedding the 20 target topics...")
topic_embeddings = model.encode(BROAD_TOPICS, show_progress_bar=True)

print("Assigning songs to the closest zero-shot topic via Cosine Similarity...")
# Process in batches to avoid taking too much RAM if the matrix is huge, though 53k x 20 is only ~1M elements
assigned_topics = []

for idx, row in df.iterrows():
    song_id = row['song_id']
    if song_id in id_to_idx:
        song_idx = id_to_idx[song_id]
        song_emb = embeddings[song_idx].reshape(1, -1)
        
        # Calculate cosine similarity against all 20 topic embeddings
        sims = cosine_similarity(song_emb, topic_embeddings)[0]
        
        # Find the index of the best matching topic
        best_match_idx = np.argmax(sims)
        assigned_topics.append(BROAD_TOPICS[best_match_idx])
    else:
        assigned_topics.append("Unknown")

df['Embedding_ZeroShot_Topic'] = assigned_topics

print("\n--- Zero-Shot Topic Distribution ---")
print(df['Embedding_ZeroShot_Topic'].value_counts())

print("\nSaving results back to lyrics_analyzed_full.csv...")
df.to_csv('lyrics_analyzed_full.csv', index=False, encoding='utf-8-sig')
print("SUCCESS!")
