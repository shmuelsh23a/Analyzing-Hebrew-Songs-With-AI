import csv
import os

CLEAN_LYRICS_FILE = os.path.join(os.path.expanduser('~'), 'Downloads', 'clean_lyrics.csv')
EMBEDDING_OUTPUT_FILE = os.path.join(os.path.expanduser('~'), 'Downloads', 'lyrics_for_embedding.csv')

def prepare_for_embedding():
    print("Loading cleaned dataset...")
    
    # Check if the file exists
    if not os.path.exists(CLEAN_LYRICS_FILE):
        print(f"Error: Could not find {CLEAN_LYRICS_FILE}")
        return

    # Read the data
    with open(CLEAN_LYRICS_FILE, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    print(f"Loaded {len(rows)} songs.")

    # 1. Add song_id to the master CSV if it doesn't exist
    has_id_column = 'song_id' in fieldnames
    if not has_id_column:
        fieldnames.insert(0, 'song_id')
    
    embedding_data = []

    print("Processing and assigning IDs...")
    for idx, row in enumerate(rows):
        # Assign ID (e.g., song_00001)
        song_id = f"song_{idx+1:05d}"
        
        if not has_id_column:
            row['song_id'] = song_id
            
        # Clean lyrics for embedding (replace newlines/carriage returns with space if any exist)
        # Ensure it's a single flat string. Keeping punctuation intact.
        raw_lyrics = row.get('lyrics', '')
        flat_lyrics = raw_lyrics.replace('\n', ' ').replace('\r', ' ').strip()
        
        # Add to the embedding export list
        embedding_data.append({
            'song_id': row.get('song_id', song_id),
            'lyrics': flat_lyrics
        })

    # 2. Overwrite master CSV with the new IDs
    if not has_id_column:
        print("Saving updated clean_lyrics.csv with song_id column...")
        with open(CLEAN_LYRICS_FILE, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        print("clean_lyrics.csv already has song_id column. Skipping overwrite.")

    # 3. Export the 2-column embedding file
    print(f"Saving {len(embedding_data)} rows to {EMBEDDING_OUTPUT_FILE}...")
    with open(EMBEDDING_OUTPUT_FILE, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['song_id', 'lyrics'])
        writer.writeheader()
        writer.writerows(embedding_data)

    print("Success! Data is ready for embeddings.")

if __name__ == "__main__":
    prepare_for_embedding()
