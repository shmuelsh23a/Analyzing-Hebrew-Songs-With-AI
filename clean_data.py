import os
import csv
import re
from difflib import SequenceMatcher
from collections import defaultdict
import datetime

# Output file path from scraper
INPUT_FILE = os.path.join(os.path.expanduser('~'), 'Downloads', 'raw_lyrics.csv')
OUTPUT_FILE = os.path.join(os.path.expanduser('~'), 'Downloads', 'clean_lyrics.csv')

def is_hebrew_word(word):
    """Check if a word contains at least one Hebrew character."""
    return bool(re.search(r'[\u0590-\u05FF]', word))

def calculate_hebrew_word_ratio(text):
    """Calculate the ratio of Hebrew words to total words in a text."""
    if not text:
        return 0.0
    words = text.split()
    if not words:
        return 0.0
    
    hebrew_word_count = sum(1 for word in words if is_hebrew_word(word))
    return hebrew_word_count / len(words)

def similar(a, b):
    """Calculate sequence similarity ratio between two strings."""
    return SequenceMatcher(None, a, b).ratio()

def clean_and_deduplicate():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Could not find input file at {INPUT_FILE}")
        return

    print("Loading original dataset...")
    # 1. Load data
    raw_data = []
    with open(INPUT_FILE, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_data.append(row)
    
    total_original = len(raw_data)
    print(f"Loaded {total_original} rows.")

    # 2. Filter out non-Hebrew songs (Requires 80%+ Hebrew words)
    print("Filtering out songs with < 80% Hebrew words...")
    hebrew_filtered = []
    for row in raw_data:
        lyrics = row.get('lyrics', '')
        if calculate_hebrew_word_ratio(lyrics) >= 0.8:
            hebrew_filtered.append(row)
    
    filtered_count = len(hebrew_filtered)
    print(f"Retained {filtered_count} rows ({total_original - filtered_count} removed as non-Hebrew).")

    # 3. Deduplicate 
    print("Deduplicating similar songs (grouping by title)...")
    
    # Group by normalized title
    title_groups = defaultdict(list)
    for row in hebrew_filtered:
        title = row.get('title', '').strip()
        # Create a normalized version of the title to group slightly different spellings
        normalized_title = re.sub(r'[\W_]+', '', title) if title else 'Unknown'
        title_groups[normalized_title].append(row)

    final_unique_songs = []
    
    # Process each title group independently
    for title, group in title_groups.items():
        if len(group) == 1:
            final_unique_songs.append(group[0])
            continue
            
        group_uniques = []
        
        for candidate in group:
            matched = False
            for existing in group_uniques:
                lyrics_sim = similar(candidate.get('lyrics', ''), existing.get('lyrics', ''))
                
                # If lyrics are 80% similar, consider them a duplicate
                if lyrics_sim >= 0.8:
                    matched = True
                    # Combine artists if not already in the string
                    new_artist = candidate.get('artist', '').strip()
                    existing_artists = [a.strip() for a in existing.get('artist', '').split(',')]
                    
                    if new_artist and new_artist not in existing_artists:
                        existing['artist'] += f", {new_artist}"
                    break
            
            if not matched:
                group_uniques.append(candidate)
                
        final_unique_songs.extend(group_uniques)

    deduplicated_count = len(final_unique_songs)
    print(f"Deduplicated down to {deduplicated_count} unique songs ({filtered_count - deduplicated_count} duplicates combined).")

    # 4. Save to CSV
    print(f"Saving to {OUTPUT_FILE}...")
    headers = ['artist', 'title', 'lyrics', 'url']
    with open(OUTPUT_FILE, mode='w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(final_unique_songs)
        
    print("Done!")

if __name__ == "__main__":
    start_time = datetime.datetime.now()
    clean_and_deduplicate()
    print(f"Process took {datetime.datetime.now() - start_time}")
