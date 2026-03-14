import pandas as pd

import numpy as np

import os

import matplotlib.pyplot as plt

import seaborn as sns

from bertopic import BERTopic

from umap import UMAP

from hdbscan import HDBSCAN

import torch

from transformers import pipeline

from tqdm.notebook import tqdm



plt.style.use('ggplot')

# Enable Hebrew fonts in matplotlib

# You may need to specify a specific font if Windows doesn't render it by default

# e.g. plt.rcParams['font.family'] = 'Arial'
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



df_merged = pd.merge(df_ids, df_clean, on='song_id', how='left')

df_valid = df_merged.dropna(subset=['lyrics']).copy()

valid_indices = df_valid.index.tolist()



# Filter embeddings to match rows that definitely have lyrics

valid_embeddings = embeddings[valid_indices]

songs_texts = df_valid['lyrics'].tolist()



print(f"Final valid songs for modeling: {len(songs_texts)}")
# Create UMAP and HDBSCAN models with specific random states for reproducibility

umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42)

hdbscan_model = HDBSCAN(min_cluster_size=15, metric='euclidean', cluster_selection_method='eLeaf', prediction_data=True)



# Initialize BERTopic 

topic_model = BERTopic(

    umap_model=umap_model,

    hdbscan_model=hdbscan_model,

    language="multilingual",

    calculate_probabilities=True,

    verbose=True

)



# Fit exactly on the precomputed embeddings

print("Fitting BERTopic...")

topics, probs = topic_model.fit_transform(songs_texts, valid_embeddings)



df_valid['Topic'] = topics

print("Topic modeling complete!")
# View top topics

topic_info = topic_model.get_topic_info()

display(topic_info.head(10))



# Visualize the Intertopic Distance Map

fig = topic_model.visualize_topics()

fig.show()



# Visualize Barchart of Top Words per Topic

fig2 = topic_model.visualize_barchart(top_n_topics=8)

fig2.show()
device = 0 if torch.cuda.is_available() else -1

print(f"Using device: {'GPU (CUDA)' if device == 0 else 'CPU'}")



sentiment_pipeline = pipeline(

    "sentiment-analysis",

    model="dicta-il/dictabert-sentiment",

    device=device,

    truncation=True,

    max_length=512 # Truncate to first 512 tokens to save memory and time

)



print("Running sentiment analysis in batches...")



sentiments = []

BATCH_SIZE = 8



for i in tqdm(range(0, len(songs_texts), BATCH_SIZE), desc="Sentiment Batch"):

    batch = songs_texts[i : i+BATCH_SIZE]

    results = sentiment_pipeline(batch)

    sentiments.extend(results)

    

    # Periodically clear GPU cache

    if device == 0 and i % 200 == 0:

        torch.cuda.empty_cache()



df_valid['Sentiment_Label'] = [res['label'] for res in sentiments]

df_valid['Sentiment_Score'] = [res['score'] for res in sentiments]



display(df_valid[['title', 'artist', 'Topic', 'Sentiment_Label', 'Sentiment_Score']].head(10))
emo_pipeline = pipeline(

    "text-classification",

    model="avichr/heBERT_sentiment_analysis",

    return_all_scores=True,

    device=device,

    truncation=True,

    max_length=512

)



print("Running emotion extraction in batches...")

emo_results = []

for i in tqdm(range(0, len(songs_texts), BATCH_SIZE), desc="Emotion Batch"):

    batch = songs_texts[i : i+BATCH_SIZE]

    batch_res = emo_pipeline(batch)

    emo_results.extend(batch_res)

    if device == 0 and i % 200 == 0:

        torch.cuda.empty_cache()



# Extract specific emotions into columns

emotions_list = ['anger', 'disgust', 'anticipation', 'fear', 'joy', 'sadness', 'surprise', 'trust']

for emotion in emotions_list:

    try:

        df_valid[f'Emo_{emotion}'] = [[score['score'] for score in res if emotion in score['label'].lower()][0] for res in emo_results]

    except IndexError:

        pass 



display(df_valid.head(3))
from sklearn.metrics.pairwise import cosine_similarity



# Create a mapping of index to embedding so we can group by artist

df_valid['embedding_idx'] = range(len(df_valid))



# Calculate mean embedding for each artist

artist_embeddings = {}

for artist, group in df_valid.groupby('artist'):

    if len(group) >= 5: # Only consider artists with at least 5 songs for stability

        indices = group['embedding_idx'].tolist()

        mean_emb = np.mean(valid_embeddings[indices], axis=0)

        artist_embeddings[artist] = mean_emb



artists = list(artist_embeddings.keys())

emb_matrix = np.array(list(artist_embeddings.values()))



# Compute similarity matrix

similarity_matrix = cosine_similarity(emb_matrix)

df_sim = pd.DataFrame(similarity_matrix, index=artists, columns=artists)



print("Top 5 most similar artist pairs:")

pairs = df_sim.unstack().reset_index()

pairs.columns = ['Artist A', 'Artist B', 'Similarity']

pairs = pairs[pairs['Artist A'] != pairs['Artist B']]

pairs['sorted_pair'] = pairs.apply(lambda row: tuple(sorted([row['Artist A'], row['Artist B']])), axis=1)

pairs = pairs.drop_duplicates(subset=['sorted_pair']).sort_values('Similarity', ascending=False)

display(pairs.head(5))
ner_pipeline = pipeline(

    "ner",

    model="dicta-il/dictabert-joint",

    aggregation_strategy="simple",

    device=device,

    max_length=512,

    truncation=True

)



print("Running NER...")

locations = []

for i in tqdm(range(0, len(songs_texts), BATCH_SIZE), desc="NER Batch"):

    batch = songs_texts[i : i+BATCH_SIZE]

    batch_res = ner_pipeline(batch)

    

    for song_entities in batch_res:

        song_locs = [ent['word'] for ent in song_entities if 'LOC' in ent.get('entity_group', '')]

        locations.append(", ".join(song_locs))

        

    if device == 0 and i % 200 == 0:

        torch.cuda.empty_cache()



df_valid['Locations_Mentioned'] = locations

display(df_valid[df_valid['Locations_Mentioned'] != ''][['title', 'Locations_Mentioned']].head(5))
def calculate_ttr(text):

    words = str(text).split()

    if len(words) == 0:

        return 0

    types = set(words)

    return len(types) / len(words)



df_valid['Lexical_Richness_TTR'] = df_valid['lyrics'].apply(calculate_ttr)

df_valid['Word_Count'] = df_valid['lyrics'].apply(lambda x: len(str(x).split()))



plt.figure(figsize=(10,6))

sns.scatterplot(data=df_valid, x='Word_Count', y='Lexical_Richness_TTR', hue='Sentiment_Label', alpha=0.6)

plt.title("Lyrical Complexity (TTR) vs Word Count")

plt.show()



print("Artists with highest average lexical richness (min 5 songs):")

richness_df = df_valid.groupby('artist').filter(lambda x: len(x) >= 5).groupby('artist')['Lexical_Richness_TTR'].mean().sort_values(ascending=False)

display(richness_df.head(10))
output_file = os.path.join(os.path.expanduser('~'), 'Downloads', 'lyrics_analyzed_full.csv')

df_valid.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"Saved fully analyzed dataset to {output_file}")
