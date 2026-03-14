import pandas as pd
import google.generativeai as genai
import json
import time
import os
import sys

# Force UTF-8 encoding for standard output to avoid UnicodeEncodeError on Windows
sys.stdout.reconfigure(encoding='utf-8')

# Setup Google AI Studio
API_KEY = "AIzaSyCfjAWuVNPagpskx2afQnPtZKNMvub6p6A"
project_name = "projects/1060350150570"  # FYI
genai.configure(api_key=API_KEY)

# Use gemini-2.5-flash-lite-preview for the fast and lightweight preview model
# Make sure you have `google-generativeai` installed (pip install google-generativeai)
model = genai.GenerativeModel('gemini-3.1-flash-lite-preview')

INPUT_CSV = 'lyrics_analyzed_full.csv'
if not os.path.exists(INPUT_CSV):
    INPUT_CSV = 'clean_lyrics.csv' # Fallback
    
OUTPUT_CSV = 'llm_analysis_results.csv'
CHECKPOINT_INTERVAL = 50

BROAD_TOPICS = [
    "Love & Romance", "Breakup & Heartbreak", "Friendship", "Betrayal & Infidelity",
    "Pain & Emotional Suffering", "Nostalgia & Growing Up", "Parents & Family",
    "Mortality, Bereavement & Memorial", "Anger & Rebellion", "Substance Use & Alcohol",
    "Aspirations & Dreams", "Resilience & Empowerment", "Wealth, Fame & Materialism",
    "Partying & Escapism", "Politics & Social Commentary", "Religion & Faith",
    "Sexuality & Desire", "War & Battle", "Patriotic Songs", "Holidays & Shabbat"
]

def analyze_lyrics_with_llm(lyrics):
    topics_list_str = ", ".join(f'"{t}"' for t in BROAD_TOPICS)
    prompt = f"""
Analyze the following Hebrew song lyrics. 
You must provide the output ONLY as a strict JSON object with no additional markdown or text.
The JSON should have these keys:
- "broad_topic": Must be STRICTLY one of these exact strings: [{topics_list_str}]. Pick the most relevant one.
- "specific_theme": A 1-3 word highly specific theme the LLM came up with creatively (e.g. "Toxic relationship", "Drafting to the army", "Weekend celebration").
- "sentiment": The sentiment of the song, strictly one of: "Positive", "Negative", "Neutral".
- "detailed_sentiment": A more nuanced description of the exact emotion or mood of the song (e.g., "Nostalgic and longing", "Angry and rebellious", "Joyful celebration", "Deeply melancholic").
- "summary": A one-sentence summary of what the song is about.

Lyrics to analyze:
{lyrics}
"""
    try:
        response = model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json"}
        )
        parsed = json.loads(response.text)
        # Handle cases where the LLM wraps the result in a list
        if isinstance(parsed, list) and len(parsed) > 0:
            return parsed[0]
        return parsed
    except Exception as e:
        print(f"Error calling LLM: {str(e)}")
        return {"broad_topic": "Unknown", "specific_theme": "Unknown", "sentiment": "Unknown", "detailed_sentiment": "Unknown", "summary": f"Error: {str(e)}", "input_tokens": 0, "output_tokens": 0}

# Pricing for Gemini 2.5 Pro (per 1M tokens)
INPUT_PRICE_PER_M = 0.5
OUTPUT_PRICE_PER_M = 3.00
SPENDING_LIMIT = 100.00

def main():
    global SPENDING_LIMIT
    print(f"Loading data from {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    
    # Filter valid lyrics
    invalid_mask = df['lyrics'].isna() | (df['lyrics'].str.strip() == '')
    df_valid = df[~invalid_mask].copy().reset_index(drop=True)
    print(f"Total valid songs to process: {len(df_valid)}")

    # Load existing results if they exist to support resuming
    if os.path.exists(OUTPUT_CSV):
        df_results = pd.read_csv(OUTPUT_CSV)
        processed_ids = set(df_results['song_id'].astype(str).tolist())
        total_spent = df_results['estimated_cost'].sum() if 'estimated_cost' in df_results.columns else 0.0
        print(f"Loaded {len(processed_ids)} previously processed songs. Total spent so far: ${total_spent:.2f}. Resuming...")
    else:
        df_results = pd.DataFrame(columns=['song_id', 'llm_broad_topic', 'llm_specific_theme', 'llm_sentiment', 'llm_detailed_sentiment', 'llm_summary', 'estimated_cost'])
        processed_ids = set()
        total_spent = 0.0

    new_results = []
    processed_count = 0
    
    for idx, row in df_valid.iterrows():
        song_id = str(row.get('song_id', idx))
        
        if song_id in processed_ids:
            continue
            
        print(f"[{processed_count+1}/{len(df_valid)}] Analyzing song ID {song_id} -> {row.get('title', 'Unknown')}...")
        
        analysis = analyze_lyrics_with_llm(str(row['lyrics']))
        
        # Print LLM Result
        broad_topic = analysis.get('broad_topic', 'Unknown')
        specific = analysis.get('specific_theme', 'Unknown')
        sentiment = analysis.get('sentiment', 'Unknown')
        print(f"   --> {broad_topic} | Theme: '{specific}' | Sentiment: {sentiment}")
        
        # Estimate cost based on rough token counts (assume 1 word = 2.5 tokens for Hebrew)
        # You can use the model's actual token count methods if preferred, but this is a fast proxy
        word_count = len(str(row['lyrics']).split())
        est_input_tokens = word_count * 2.5 + 120
        est_output_tokens = 60
        
        est_cost = (est_input_tokens / 1_000_000 * INPUT_PRICE_PER_M) + (est_output_tokens / 1_000_000 * OUTPUT_PRICE_PER_M)
        total_spent += est_cost
        
        new_row = {
            'song_id': song_id,
            'llm_broad_topic': analysis.get('broad_topic', 'Unknown'),
            'llm_specific_theme': analysis.get('specific_theme', 'Unknown'),
            'llm_sentiment': analysis.get('sentiment', 'Unknown'),
            'llm_detailed_sentiment': analysis.get('detailed_sentiment', 'Unknown'),
            'llm_summary': analysis.get('summary', 'Unknown'),
            'estimated_cost': est_cost
        }
        
        new_results.append(new_row)
        processed_count += 1
        
        if total_spent >= SPENDING_LIMIT:
            print(f"\n[WARNING] Spending limit of ${SPENDING_LIMIT} has been reached!")
            user_choice = input("Do you want to continue processing and exceed the limit? (y/n): ")
            if user_choice.lower() == 'y':
                print(f"Increasing spending limit by another $100.00...")
                SPENDING_LIMIT += 100.00
            else:
                print("Stopping execution gracefully.")
                break
            
        # Incremental save every N rows
        if processed_count % CHECKPOINT_INTERVAL == 0:
            temp_df = pd.DataFrame(new_results)
            if not os.path.exists(OUTPUT_CSV):
                temp_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
            else:
                temp_df.to_csv(OUTPUT_CSV, mode='a', header=False, index=False, encoding='utf-8-sig')
            new_results = []
            print(f"Checkpoint saved at {processed_count} songs.")
            
        # Optional: Add sleep to respect rate limits (Standard is 15 RPM for free tier)
        # Uncomment this if you face Quota limit errors
        time.sleep(4) 
        
    # Save the remaining
    if new_results:
        temp_df = pd.DataFrame(new_results)
        if not os.path.exists(OUTPUT_CSV):
            temp_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
        else:
            temp_df.to_csv(OUTPUT_CSV, mode='a', header=False, index=False, encoding='utf-8-sig')
            
    print("Done processing all songs!")

if __name__ == "__main__":
    main()
