import pandas as pd
import numpy as np
import os
import torch
import sys
from transformers import pipeline
from tqdm import tqdm

sys.stdout.reconfigure(encoding='utf-8')

CLEAN_LYRICS_FILE = 'clean_lyrics.csv'
IDS_FILE = 'embedding_ids.csv'
CHECKPOINT_EMOTION = 'checkpoint_emotion.csv'

print("Loading dataset for Emotion Extraction...")
df_clean = pd.read_csv(CLEAN_LYRICS_FILE)
df_ids = pd.read_csv(IDS_FILE)

df_clean['song_id'] = df_ids['song_id']
df_merged = pd.merge(df_ids, df_clean, on='song_id', how='left')
df_valid = df_merged.dropna(subset=['lyrics']).copy()

songs_texts = df_valid['lyrics'].tolist()
song_ids = df_valid['song_id'].tolist()
print(f"Loaded {len(songs_texts)} valid songs.")

device = 0 if torch.cuda.is_available() else -1
print(f"Using device: {'GPU (CUDA)' if device == 0 else 'CPU'}")

emo_pipeline = pipeline(
    "text-classification",
    model="avichr/heBERT_emotion",
    return_all_scores=True,
    device=device,
    truncation=True,
    max_length=512
)

emotions_list = ['anger', 'disgust', 'anticipation', 'fear', 'joy', 'sadness', 'surprise', 'trust']
emo_data = {emo: [] for emo in emotions_list}
processed_emo = 0

if os.path.exists(CHECKPOINT_EMOTION):
    try:
        df_emo = pd.read_csv(CHECKPOINT_EMOTION)
        processed_emo = len(df_emo)
        if processed_emo > 0:
            for emo in emotions_list:
                emo_data[emo] = df_emo[f'Emo_{emo}'].tolist()
            print(f"Resuming Emotion Analysis from song {processed_emo} / {len(songs_texts)}...")
    except Exception:
        processed_emo = 0
        print("Existing checkpoint corrupted. Starting fresh.")

if processed_emo == 0:
    print("Starting Emotion Extraction from beginning...")

BATCH_SIZE = 16

if processed_emo < len(songs_texts):
    print("Running in batches...")
    for i in tqdm(range(processed_emo, len(songs_texts), BATCH_SIZE), desc="Emotion Batch"):
        batch = songs_texts[i : i+BATCH_SIZE]
        try:
            batch_res = emo_pipeline(batch)
            for res in batch_res:
                for emo in emotions_list:
                    score = next((item['score'] for item in res if emo in item['label'].lower()), 0.0)
                    emo_data[emo].append(score)
            
            # Save progress incrementally
            if (i // BATCH_SIZE) % 25 == 0:
                temp_df = pd.DataFrame({'song_id': song_ids[:len(emo_data['joy'])]})
                for emo in emotions_list:
                    temp_df[f'Emo_{emo}'] = emo_data[emo]
                temp_df.to_csv(CHECKPOINT_EMOTION, index=False)
                
        except Exception as e:
            print(f"\nError at index {i}: {e}")
            break
            
        if device == 0 and i % 200 == 0:
            torch.cuda.empty_cache()

    # Final robust dump
    temp_df = pd.DataFrame({'song_id': song_ids[:len(emo_data['joy'])]})
    for emo in emotions_list:
        temp_df[f'Emo_{emo}'] = emo_data[emo]
    temp_df.to_csv(CHECKPOINT_EMOTION, index=False)
    print(f"\nSaved final Emotion dataset to {CHECKPOINT_EMOTION}")
else:
    print("\nEmotion dataset already complete!")
