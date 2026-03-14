import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.stdout.reconfigure(encoding='utf-8')

from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
import torch
from transformers import pipeline
from tqdm import tqdm

plt.style.use('ggplot')

CLEAN_LYRICS_FILE = 'clean_lyrics.csv'
IDS_FILE = 'embedding_ids.csv'
EMBEDDINGS_FILE = 'embeddings.npy'

print("Loading datasets...")
df_clean = pd.read_csv(CLEAN_LYRICS_FILE)
df_ids = pd.read_csv(IDS_FILE)
embeddings = np.load(EMBEDDINGS_FILE)

print(f"Lyrics shape: {df_clean.shape}")
print(f"IDs shape: {df_ids.shape}")
print(f"Embeddings shape: {embeddings.shape}")

# clean_lyrics.csv doesn't have song_id, but the rows exactly match embedding_ids.csv
df_clean['song_id'] = df_ids['song_id']

df_merged = pd.merge(df_ids, df_clean, on='song_id', how='left')
df_valid = df_merged.dropna(subset=['lyrics']).copy()
valid_indices = df_valid.index.tolist()

valid_embeddings = embeddings[valid_indices]
songs_texts = df_valid['lyrics'].tolist()

print(f"Final valid songs for modeling: {len(songs_texts)}")

# ---------------------------------------------------------
# BERTopic
# ---------------------------------------------------------
CHECKPOINT_TOPICS = 'checkpoint_topics.csv'
if os.path.exists(CHECKPOINT_TOPICS):
    print(f"\nResuming BERTopic from {CHECKPOINT_TOPICS}...")
    df_topics = pd.read_csv(CHECKPOINT_TOPICS)
    df_valid['Topic'] = df_topics['Topic'].values
else:
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42)
    hdbscan_model = HDBSCAN(min_cluster_size=15, metric='euclidean', cluster_selection_method='eom', prediction_data=True)
    
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        language="multilingual",
        calculate_probabilities=True,
        verbose=True
    )

    print("\nFitting BERTopic...")
    topics, probs = topic_model.fit_transform(songs_texts, valid_embeddings)
    df_valid['Topic'] = topics
    print("Topic modeling complete. Saving checkpoint...")
    df_valid[['song_id', 'Topic']].to_csv(CHECKPOINT_TOPICS, index=False)
    
    topic_info = topic_model.get_topic_info()
    print("\nTop 10 Topics:")
    print(topic_info.head(10))

    try:
        fig = topic_model.visualize_topics()
        fig.write_html("topics_visualization.html")
        print("Saved interactive visualization to topics_visualization.html")
    except Exception as e:
        print(f"Warning: Could not save visualization ({e})")

# ---------------------------------------------------------
# Sentiment Analysis
# ---------------------------------------------------------
device = 0 if torch.cuda.is_available() else -1
print(f"\nUsing device: {'GPU (CUDA)' if device == 0 else 'CPU'}")

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="dicta-il/dictabert-sentiment",
    device=device,
    truncation=True,
    max_length=512
)

CHECKPOINT_SENTIMENT = 'checkpoint_sentiment.csv'
sentiments_labels = []
sentiments_scores = []
processed_count = 0

if os.path.exists(CHECKPOINT_SENTIMENT):
    df_sent = pd.read_csv(CHECKPOINT_SENTIMENT)
    processed_count = len(df_sent)
    sentiments_labels = df_sent['Sentiment_Label'].tolist()
    sentiments_scores = df_sent['Sentiment_Score'].tolist()
    print(f"Resuming Sentiment Analysis from song {processed_count} / {len(songs_texts)}...")
else:
    print("Starting Sentiment Analysis...")

BATCH_SIZE = 8

if processed_count < len(songs_texts):
    print("Running sentiment analysis in batches...")
    for i in tqdm(range(processed_count, len(songs_texts), BATCH_SIZE), desc="Sentiment Batch"):
        batch = songs_texts[i : i+BATCH_SIZE]
        try:
            results = sentiment_pipeline(batch)
            for res in results:
                sentiments_labels.append(res['label'])
                sentiments_scores.append(res['score'])
            
            # Checkpoint every 50 batches
            if (i // BATCH_SIZE) % 50 == 0:
                pd.DataFrame({
                    'song_id': df_valid['song_id'].iloc[:len(sentiments_labels)],
                    'Sentiment_Label': sentiments_labels,
                    'Sentiment_Score': sentiments_scores
                }).to_csv(CHECKPOINT_SENTIMENT, index=False)
                
        except Exception as e:
            print(f"Error during sentiment analysis at index {i}: {e}")
            break
            
        if device == 0 and i % 200 == 0:
            torch.cuda.empty_cache()
            
    # Final save
    pd.DataFrame({
        'song_id': df_valid['song_id'].iloc[:len(sentiments_labels)],
        'Sentiment_Label': sentiments_labels,
        'Sentiment_Score': sentiments_scores
    }).to_csv(CHECKPOINT_SENTIMENT, index=False)

if len(sentiments_labels) == len(df_valid):
    df_valid['Sentiment_Label'] = sentiments_labels
    df_valid['Sentiment_Score'] = sentiments_scores
    print("\nSentiment Sample:")
    print(df_valid[['title', 'artist', 'Sentiment_Label', 'Sentiment_Score']].head(3))
else:
    print(f"\nWARNING: Sentiment processed {len(sentiments_labels)} but expected {len(df_valid)}.")

# ---------------------------------------------------------
# Emotion Analysis
# ---------------------------------------------------------
emo_pipeline = pipeline(
    "text-classification",
    model="avichr/heBERT_sentiment_analysis",
    return_all_scores=True,
    device=device,
    truncation=True,
    max_length=512
)

CHECKPOINT_EMOTION = 'checkpoint_emotion.csv'
emotions_list = ['anger', 'disgust', 'anticipation', 'fear', 'joy', 'sadness', 'surprise', 'trust']
emo_data = {emo: [] for emo in emotions_list}
processed_emo = 0

if os.path.exists(CHECKPOINT_EMOTION):
    df_emo = pd.read_csv(CHECKPOINT_EMOTION)
    processed_emo = len(df_emo)
    for emo in emotions_list:
        emo_data[emo] = df_emo[f'Emo_{emo}'].tolist()
    print(f"\nResuming Emotion Analysis from song {processed_emo} / {len(songs_texts)}...")
else:
    print("\nStarting Emotion Analysis...")

if processed_emo < len(songs_texts):
    print("Running emotion extraction in batches...")
    for i in tqdm(range(processed_emo, len(songs_texts), BATCH_SIZE), desc="Emotion Batch"):
        batch = songs_texts[i : i+BATCH_SIZE]
        try:
            batch_res = emo_pipeline(batch)
            for res in batch_res:
                for emo in emotions_list:
                    score = next((item['score'] for item in res if emo in item['label'].lower()), 0.0)
                    emo_data[emo].append(score)
            
            if (i // BATCH_SIZE) % 50 == 0:
                temp_df = pd.DataFrame({'song_id': df_valid['song_id'].iloc[:len(emo_data['joy'])]})
                for emo in emotions_list:
                    temp_df[f'Emo_{emo}'] = emo_data[emo]
                temp_df.to_csv(CHECKPOINT_EMOTION, index=False)
                
        except Exception as e:
            print(f"Error during emotion analysis at index {i}: {e}")
            break
            
        if device == 0 and i % 200 == 0:
            torch.cuda.empty_cache()

    temp_df = pd.DataFrame({'song_id': df_valid['song_id'].iloc[:len(emo_data['joy'])]})
    for emo in emotions_list:
        temp_df[f'Emo_{emo}'] = emo_data[emo]
    temp_df.to_csv(CHECKPOINT_EMOTION, index=False)
elif processed_emo == len(songs_texts) and len(emo_data['joy']) == len(songs_texts):
    # Already complete from a checkpoint, but we need to ensure it's saved correctly
    temp_df = pd.DataFrame({'song_id': df_valid['song_id'].iloc[:len(emo_data['joy'])]})
    for emo in emotions_list:
        temp_df[f'Emo_{emo}'] = emo_data[emo]
    temp_df.to_csv(CHECKPOINT_EMOTION, index=False)

if len(emo_data['joy']) == len(df_valid):
    for emo in emotions_list:
        df_valid[f'Emo_{emo}'] = emo_data[emo]
    print("\nEmotion Sample:")
    print(df_valid[['title', 'Emo_joy', 'Emo_sadness']].head(3))
else:
    print(f"\nWARNING: Emotion processed {len(emo_data['joy'])} but expected {len(df_valid)}.")

# ---------------------------------------------------------
# Artist Similarity 
# ---------------------------------------------------------
from sklearn.metrics.pairwise import cosine_similarity

df_valid['embedding_idx'] = range(len(df_valid))
artist_embeddings = {}
for artist, group in df_valid.groupby('artist'):
    if len(group) >= 5: 
        indices = group['embedding_idx'].tolist()
        mean_emb = np.mean(valid_embeddings[indices], axis=0)
        artist_embeddings[artist] = mean_emb

artists = list(artist_embeddings.keys())
emb_matrix = np.array(list(artist_embeddings.values()))

similarity_matrix = cosine_similarity(emb_matrix)
df_sim = pd.DataFrame(similarity_matrix, index=artists, columns=artists)

print("\nTop 5 most similar artist pairs:")
pairs = df_sim.unstack().reset_index()
pairs.columns = ['Artist A', 'Artist B', 'Similarity']
pairs = pairs[pairs['Artist A'] != pairs['Artist B']]
pairs['sorted_pair'] = pairs.apply(lambda row: tuple(sorted([row['Artist A'], row['Artist B']])), axis=1)
pairs = pairs.drop_duplicates(subset=['sorted_pair']).sort_values('Similarity', ascending=False)
print(pairs.head(5))

# ---------------------------------------------------------
# Location NER
# ---------------------------------------------------------
ner_pipeline = pipeline(
    "ner",
    model="dicta-il/dictabert-joint",
    aggregation_strategy="simple",
    device=device
)

CHECKPOINT_NER = 'checkpoint_ner.csv'
locations = []
processed_ner = 0

if os.path.exists(CHECKPOINT_NER):
    df_ner = pd.read_csv(CHECKPOINT_NER)
    processed_ner = len(df_ner)
    locations = df_ner['Locations_Mentioned'].fillna('').tolist()
    print(f"\nResuming NER from song {processed_ner} / {len(songs_texts)}...")
else:
    print("\nStarting NER...")

if processed_ner < len(songs_texts):
    print("Running NER in batches...")
    for i in tqdm(range(processed_ner, len(songs_texts), BATCH_SIZE), desc="NER Batch"):
        batch = songs_texts[i : i+BATCH_SIZE]
        try:
            batch_res = ner_pipeline(batch)
            for song_entities in batch_res:
                song_locs = [ent['word'] for ent in song_entities if 'LOC' in ent.get('entity_group', '')]
                locations.append(", ".join(song_locs))
                
            if (i // BATCH_SIZE) % 50 == 0:
                pd.DataFrame({
                    'song_id': df_valid['song_id'].iloc[:len(locations)],
                    'Locations_Mentioned': locations
                }).to_csv(CHECKPOINT_NER, index=False)
                
        except Exception as e:
            print(f"Error during NER at index {i}: {e}")
            break
            
        if device == 0 and i % 200 == 0:
            torch.cuda.empty_cache()

    pd.DataFrame({
        'song_id': df_valid['song_id'].iloc[:len(locations)],
        'Locations_Mentioned': locations
    }).to_csv(CHECKPOINT_NER, index=False)

if len(locations) == len(df_valid):
    df_valid['Locations_Mentioned'] = locations
    print("\nNER Locations Sample:")
    print(df_valid[df_valid['Locations_Mentioned'] != ''][['title', 'Locations_Mentioned']].head(3))
else:
    print(f"\nWARNING: NER processed {len(locations)} but expected {len(df_valid)}.")

# ---------------------------------------------------------
# TTR & Final Output
# ---------------------------------------------------------
def calculate_ttr(text):
    words = str(text).split()
    if len(words) == 0: return 0
    return len(set(words)) / len(words)

df_valid['Lexical_Richness_TTR'] = df_valid['lyrics'].apply(calculate_ttr)
df_valid['Word_Count'] = df_valid['lyrics'].apply(lambda x: len(str(x).split()))

# Only save final file if ALL steps completed successfully
if (len(sentiments_labels) == len(df_valid) and 
    len(emo_data['joy']) == len(df_valid) and 
    len(locations) == len(df_valid)):
    
    output_file = 'lyrics_analyzed_full.csv'
    df_valid.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\nSUCCESS! Saved fully analyzed dataset to {output_file}")
else:
    print("\nSCRIPT PAUSED OR INCOMPLETE. Please rerun the script to resume from checkpoints.")
