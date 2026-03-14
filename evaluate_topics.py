import pandas as pd
import numpy as np
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

# Conceptual mapping based on the User's predefined 19 Zero-Shot classes
topic_mapping = {
    0: "Love & Romance",
    1: "Breakup & Heartbreak",
    2: "Friendship",
    3: "Betrayal & Infidelity",
    4: "Pain & Emotional Suffering",
    5: "Nostalgia & Growing Up",
    6: "Parents & Family",
    7: "Mortality, Bereavement & Memorial",
    8: "Anger & Rebellion",
    9: "Substance Use & Alcohol",
    10: "Aspirations & Dreams",
    11: "Resilience & Empowerment",
    12: "Wealth, Fame & Materialism",
    13: "Partying & Escapism",
    14: "Politics & Social Commentary",
    15: "Religion & Faith",
    16: "Sexuality & Desire",
    17: "War & Battle",
    18: "Patriotic Songs",
    19: "Holidays & Shabbat"
}

print("Loading dataset...")
df_clean = pd.read_csv('clean_lyrics.csv')
df_ids = pd.read_csv('embedding_ids.csv')
embeddings = np.load('embeddings.npy')

df_clean['song_id'] = df_ids['song_id']
df_merged = pd.merge(df_ids, df_clean, on='song_id', how='left')

df_analyzed = pd.read_csv('lyrics_analyzed_full.csv')
df_merged = pd.merge(df_merged, df_analyzed[['song_id', 'Topic_1', 'Topic_1_Name']], on='song_id', how='left')

for t in df_merged['Topic_1_Name'].unique():
    print(f"\n===== Topic: {t} =====")
    sample = df_merged[df_merged['Topic_1_Name'] == t].sample(min(3, len(df_merged[df_merged['Topic_1_Name'] == t])))
    for idx, row in sample.iterrows():
        lyrics = str(row['lyrics'])[:100].replace('\n', ' ')
        print(f"Lyrics: {lyrics}...")
