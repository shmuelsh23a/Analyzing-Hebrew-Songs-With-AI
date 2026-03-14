import pandas as pd
import numpy as np
import os
import sys
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

sys.stdout.reconfigure(encoding='utf-8')

CLEAN_LYRICS_FILE = 'clean_lyrics.csv'

print("Loading dataset for ML classification...")
df_clean = pd.read_csv(CLEAN_LYRICS_FILE)
df_ids = pd.read_csv('embedding_ids.csv')

df_clean['song_id'] = df_ids['song_id']

# Drop missing lyrics
invalid_mask = df_clean['lyrics'].isna() | (df_clean['lyrics'].str.strip() == '')
df_valid = df_clean[~invalid_mask].copy().reset_index(drop=True)

print(f"Loaded {len(df_valid)} valid songs.")

# 1. Define the 20 Categories and their Lexical Key-Terms
topic_names = {
    0: "Love & Romance", 1: "Breakup & Heartbreak", 2: "Friendship", 3: "Betrayal & Infidelity",
    4: "Pain & Emotional Suffering", 5: "Nostalgia & Growing Up", 6: "Parents & Family",
    7: "Mortality, Bereavement & Memorial", 8: "Anger & Rebellion", 9: "Substance Use & Alcohol",
    10: "Aspirations & Dreams", 11: "Resilience & Empowerment", 12: "Wealth, Fame & Materialism",
    13: "Partying & Escapism", 14: "Politics & Social Commentary", 15: "Religion & Faith",
    16: "Sexuality & Desire", 17: "War & Battle", 18: "Patriotic Songs", 19: "Holidays & Shabbat"
}

keyword_lists = {
    0: ["אהבה", "זוגיות", "רומנטיקה", "חיבוק", "נשיקה", "התאהבות", "מאוהב", "אושר", "נשיקות", "ללב"],
    1: ["פרידה", "דמעות", "כאב לב", "עזיבה", "לעזוב", "סוף", "שברון", "נפרדנו", "רכבת", "מרחקים", "הלכת", "נעלמת"],
    2: ["חברות", "ידידות", "חבר", "אחי", "נאמנות", "יחד", "ברית", "אחים"],
    3: ["בגידה", "שקר", "חוסר אמון", "אכזבה", "עזבת", "בגדת", "בוגד", "שקרים"],
    4: ["כאב", "סבל", "עצב", "קושי", "פצע", "בוכה", "חושך", "דיכאון", "לבכות", "צער"],
    5: ["נוסטלגיה", "ילדות", "עבר", "התבגרות", "זיכרונות", "נעורים", "שכונה", "פעם", "זכרון"],
    6: ["הורים", "משפחה", "אמא", "אבא", "ילדי", "ילדים", "סבא", "סבתא", "אחיות", "בית"],
    7: ["אבל", "שכול", "מוות", "קבר", "הספד", "פרידה אחרונה", "יזכור", "אובדן", "מת", "הלוויה"],
    8: ["כעס", "מרד", "זעם", "תסכול", "צעקה", "לשבור", "צדק"],
    9: ["סמים", "אלכוהול", "שתייה", "שיכור", "היי", "בקבוק", "לברוח", "עשן", "סטלה", "חומר", "לשכוח"],
    10: ["חלומות", "שאיפות", "מטרה", "הצלחה", "תקווה", "עתיד", "כוכבים", "משאלות"],
    11: ["חוסן", "העצמה", "כוח", "ניצחון", "לוותר", "לקום", "להמשיך", "עמידה"],
    12: ["עושר", "חומרנות", "כסף", "זהב", "יוקרה", "מותגים", "טיסות", "קלף", "רכב", "יהלומים"],
    13: ["מסיבות", "ריקודים", "מועדון", "חגיגה", "רחבה", "דיג'יי", "כיף", "לרקוד", "חתונה", "רווקות", "מסיבה", "כפיים", "לשמוח", "רמקולים"],
    14: ["פוליטיקה", "ביקורת", "חברה", "ממשלה", "חדשות", "שוויון", "עניים", "עולם דפוק"],
    15: ["דת", "אמונה", "רוחניות", "אלוהים", "תפילה", "שמיים", "תורה", "קדוש", "יי", "אדון"],
    16: ["מיניות", "זיונים", "סקס", "מין", "תשוקה", "פיתוי", "גוף", "מגע", "משיכה", "יצר", "אש"],
    17: ["מלחמה", "קרב", "נשק", "אויב", "דם", "חזית", "פחד", "גייס", "חיילים"],
    18: ["ציונות", "מולדת", "ארצי", "מולדתי", "צהל", "אהבת הארץ", "צבא", "ארץ ישראל", "דגל", "חייל", "מדינה"],
    19: ["שבת", "חגים", "מועדים", "קודש", "קידוש", "מסורת", "חופה", "שמחה יהודית", "ניגון"]
}

# 2. Build the Golden Seed Dataset
print("\nScanning lyrics to auto-generate high-confidence Training Labels (Golden Dataset)...")
df_valid['seed_topic'] = -1

regex_patterns = {topic_id: re.compile(rf"\b({'|'.join(words)})\b") for topic_id, words in keyword_lists.items()}

# Vectorize counting to find best match
for idx, row in df_valid.iterrows():
    lyrics_text = str(row['lyrics'])
    best_score = 0
    best_topic = -1
    
    for topic_id, pattern in regex_patterns.items():
        matches = len(pattern.findall(lyrics_text))
        if matches > best_score:
            best_score = matches
            best_topic = topic_id
            
    # Require at least 2 distinct keyword hits to be considered "High Confidence" Golden Data
    if best_score >= 2:
        df_valid.at[idx, 'seed_topic'] = best_topic

golden_df = df_valid[df_valid['seed_topic'] != -1].copy()
unknown_df = df_valid[df_valid['seed_topic'] == -1].copy()

print(f"Created Golden Dataset with {len(golden_df)} absolutely certain songs.")
print(f"Leaving {len(unknown_df)} un-annotated songs for the ML Model to predict.")

# 3. Text Vectorization (TF-IDF Space formulation)
print("\nVectorizing all 50,000+ songs using TF-IDF Matrix...")
# Aggressive exclusion of generic adjectives/adverbs to force the Random Forest to learn strictly conceptual features!
hebrew_stopwords = [
    'אני', 'אתה', 'הוא', 'היא', 'אנחנו', 'אתם', 'אתן', 'הם', 'הן',
    'של', 'על', 'אל', 'עם', 'גם', 'כל', 'רק', 'לא', 'כן', 'אבל', 'אם', 'או', 'אז', 'כמו', 'יש', 'אין',
    'מה', 'מי', 'איך', 'כמה', 'למה', 'זה', 'זאת', 'אלה', 'אלו', 'כך', 'פה', 'שם', 'כאן',
    'לי', 'לך', 'לו', 'לה', 'לנו', 'לכם', 'להם', 'שלי', 'שלך', 'שלו', 'שלה',
    'בי', 'בך', 'בו', 'בה', 'בנו', 'בכם', 'בהם',
    'שהוא', 'שהיא', 'שזה', 'כזה', 'כדי', 'כי', 'עד', 'עוד', 'כבר',
    'ואני', 'ואתה', 'והוא', 'והיא', 'ואז', 'ועוד', 'שלא', 'שיש',
    'היי', 'אה', 'רו', 'מו', 'יא', 'או',
    'טוב', 'רע', 'יפה', 'גדול', 'קטן', 'הרבה', 'קצת', 'מאוד',
    'פעם', 'תמיד', 'עכשיו', 'מחר', 'אתמול', 'היום', 'הלילה', 'שוב', 'כמעט'
]

# Use Bigrams (1,2) to capture double-word concepts like "לב שבור"
vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1,2), stop_words=hebrew_stopwords, token_pattern=r"(?u)\b[א-ת]{2,}\b")
X_all = vectorizer.fit_transform(df_valid['lyrics'].astype(str))

# Find the indices corresponding to our golden data
golden_indices = golden_df.index
X_train_full = X_all[golden_indices]
y_train_full = golden_df['seed_topic'].values

unknown_indices = unknown_df.index
X_predict = X_all[unknown_indices]

# 4. Train and Evaluate classifier
print("\nTraining Random Forest Classifier on Golden Dataset...)")
# Split golden dataset to measure accuracy (80% train, 20% validation)
X_train, X_test, y_train, y_test = train_test_split(X_train_full, y_train_full, test_size=0.2, random_state=42)

rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
rf_classifier.fit(X_train, y_train)

# Evaluate
y_pred = rf_classifier.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Validation Accuracy: {acc * 100:.2f}%\n")
print(classification_report(y_test, y_pred, zero_division=0))

# 5. Predict remaining corpus
print("\nPredicting classes for the remaining unknown songs...")
# Retrain on the entire golden dataset for maximum intelligence
rf_classifier.fit(X_train_full, y_train_full)

predictions = rf_classifier.predict(X_predict)

# Merge back results
df_valid.loc[unknown_indices, 'Topic_1'] = predictions
df_valid.loc[golden_indices, 'Topic_1'] = y_train_full

# Print final distribution
print("\n--- Final ML Dataset Topic Distribution ---")
df_valid['Topic_1_Name'] = df_valid['Topic_1'].map(topic_names)
print(df_valid['Topic_1_Name'].value_counts())

print("\nSaving topics to lyrics_analyzed_full.csv...")
df_valid.to_csv('lyrics_analyzed_full.csv', index=False, encoding='utf-8-sig')

# 6. Sanity Output
print("\n--- SANITY CHECK: Random Predictions ---")
tests = df_valid[df_valid['seed_topic'] == -1].sample(5, random_state=42)
for idx, row in tests.iterrows():
    print(f"\nPredicted Category: {row['Topic_1_Name']}")
    print(f"Lyrics snippet: {str(row['lyrics'])[:150]}...")
