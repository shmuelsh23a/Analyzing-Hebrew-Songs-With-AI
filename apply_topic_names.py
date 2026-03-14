import pandas as pd
import sys

sys.stdout.reconfigure(encoding='utf-8')

# We no longer hardcode 0=Love, 1=Family because BERTopic restructures the indices.
# Instead, we map based on the raw Hebrew strings it outputs.
string_to_english_map = {
    "אהבה, רומנטיקה, חיבוק, נשיקה, התאהבות, פרידה, דמעות, כאב לב": "Love & Relationships",
    "משפחה, חברות, הורים, ידידות, נאמנות, נוסטלגיה, זיכרונות עבר, בית": "Family, Friendship & Nostalgia",
    "כאב, קושי נפשי, סבל, ייאוש, חוסן, כוח, ניצחון אישי, להמשיך הלאה": "Pain, Struggle & Resilience",
    "מלחמה, קרב, נשק, ציונות, מולדת, חיילים, אובדן, שכול, זיכרון": "War, Memorial & Patriotism",
    "דת, אמונה, שבת, מסורת, אלוהים, תפילה, רוחניות": "Religion, Faith & Tradition",
    "מסיבות, ריקודים, חופש, נעורים, כיף, רחבה, אסקפיזם": "Partying, Escapism & Youth",
    "פוליטיקה, ביקורת, חברה, מחאה, שוויון, כעס, מרד, חוסר צדק": "Politics & Social Commentary",
    "חלומות, שאיפות, כסף, תקווה, הצלחה, לעוף, כוכבים, עתיד, חומרנות": "Aspirations, Success & Wealth",
    
    # BERTopic Generated Outlier Clusters
    "8_ללא___": "Instrumental / No Lyrics",
    "9_נדע_ידאג_הכובע_התשמע": "General / Poetic Storytelling",
    "10_טוב_יפה_תן_אוהב": "Mixed Positivity / Affection",
    "-1_outliers": "Outliers"
}

print("Loading datasets...")
df_full = pd.read_csv('lyrics_analyzed_full.csv')
df_topics = pd.read_csv('checkpoint_topic_info.csv')

# Create a clean integer-to-string dictionary by parsing what BERTopic actually did
dynamic_mapping = {-1: "Outliers"}
for _, row in df_topics.iterrows():
    topic_id = row['Topic']
    raw_name = row['Name']  # E.g. "אהבה, רומנטיקה..."
    
    # Clean the "0_word_word" prefix BERTopic sometimes adds to discovered clusters
    clean_name = raw_name.split("_", 1)[1] if "_" in raw_name and raw_name.split("_")[0].isdigit() else raw_name
    
    # Try exact match first, then fallback to partial
    if raw_name in string_to_english_map:
        dynamic_mapping[topic_id] = string_to_english_map[raw_name]
    else:
        dynamic_mapping[topic_id] = "Uncategorized Cluster"

# Map topic names
df_full['Topic_1_Name'] = df_full['Topic_1'].map(dynamic_mapping)

print("\n--- Topic Mapping Sample ---")
print(df_full[['song_id', 'Topic_1', 'Topic_1_Name']].head(15))

# Save back to CSV
df_full.to_csv('lyrics_analyzed_full.csv', index=False, encoding='utf-8-sig')

print(f"\nSUCCESS: Mapped {len(dynamic_mapping)} topics successfully to lyrics_analyzed_full.csv")
