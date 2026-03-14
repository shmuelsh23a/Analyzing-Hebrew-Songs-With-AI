import pandas as pd
import os

def main():
    print("Reading llm_analysis_results.csv...")
    df_results = pd.read_csv('llm_analysis_results.csv')

    orig_len = len(df_results)
    # Remove duplicate song_ids, keeping the last one (assuming it's a retry/update)
    df_results = df_results.drop_duplicates(subset=['song_id'], keep='last')
    print(f"Dropped {orig_len - len(df_results)} duplicate rows from results.")

    print("Reading lyrics_analyzed_full.csv for metadata (artist, title, url)...")
    df_full = pd.read_csv('lyrics_analyzed_full.csv', usecols=['song_id', 'artist', 'title', 'url'])
    df_full = df_full.drop_duplicates(subset=['song_id'], keep='first')

    print("Merging...")
    # Left join df_full metadata onto df_results
    df_merged = pd.merge(df_full, df_results, on='song_id', how='right')

    # Reorder columns: song_id, artist, title, url, then the rest
    cols = df_merged.columns.tolist()
    for c in ['song_id', 'artist', 'title', 'url']:
        if c in cols:
            cols.remove(c)
            
    final_cols = ['song_id', 'artist', 'title', 'url'] + cols
    df_merged = df_merged[final_cols]

    print(f"Final shape: {df_merged.shape}")
    missing_meta = df_merged['title'].isna().sum()
    print(f"Rows missing metadata: {missing_meta}")

    df_merged.to_csv('llm_analysis_results.csv', index=False)
    print("Saved to llm_analysis_results.csv successfully.")

if __name__ == "__main__":
    main()
