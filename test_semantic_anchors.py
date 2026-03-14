import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util
import sys

sys.stdout.reconfigure(encoding='utf-8')

# 1. Provide the exact labels the user wants for 20 categories
topic_anchors = {
    0: "שיר זה עוסק באהבה רומנטית, זוגיות, חיבוקים, ונשיקות בין בני זוג", # Love & Romance
    1: "שיר זה עוסק בפרידה, לב שבור, עצב על מערכת יחסים שנגמרה, וגעגוע לאקס", # Breakup & Heartbreak
    2: "שיר זה עוסק בחברות, ידידות אמת בין חברים, ונאמנות לאחים", # Friendship
    3: "שיר זה עוסק בבגידה באמון, שקרים, וחוסר נאמנות בתוך מערכת יחסים", # Betrayal & Infidelity
    4: "שיר זה עוסק בכאב נפשי עמוק, דיכאון, סבל, ייאוש, ובכי בחושך", # Pain & Emotional Suffering
    5: "שיר זה עוסק בנוסטלגיה, זיכרונות מתקופת הילדות, געגוע לעבר ולשכונה", # Nostalgia & Growing Up
    6: "שיר זה עוסק במשפחה, אהבה להורים, אמא ואבא, סבא וסבתא, ילדים, ואחים", # Parents & Family
    7: "שיר זה עוסק באבל, מוות של אדם אהוב, הספד, פרידה אחרונה וזיכרון", # Mortality, Bereavement & Memorial
    8: "שיר זה עוסק בכעס רב, זעם, תסכול, ורצון למרוד או לשבור דברים", # Anger & Rebellion
    9: "שיר זה עוסק בשימוש בסמים, שתיית אלכוהול, שכרות, סטלנות, והתמכרות לחומרים", # Substance Use & Alcohol
    10: "שיר זה עוסק בחלומות גדולים, שאיפות להצלחה בעתיד, טיפוס למעלה ותקווה", # Aspirations & Dreams
    11: "שיר זה עוסק בחוסן נפשי, מאבק אישי, ניצחון על קשיים, כוח לא לוותר ולהמשיך הלאה", # Resilience & Empowerment
    12: "שיר זה עוסק בכסף רב, עושר מופלג, מותגי יוקרה, רכוש, תהילה, וחומרנות", # Wealth, Fame & Materialism
    13: "שיר זה עוסק במסיבות, ריקודים במועדון, רחבת הריקודים, דיג'יי, חתונה, עשיית חיים, ואסקפיזם", # Partying & Escapism
    14: "שיר זה עוסק בפוליטיקה, ביקורת חברתית, מחאה נגד הממשלה, אי שוויון, ומצב כלכלי קשה", # Politics & Social Commentary
    15: "שיר זה עוסק בדת, אמונה באלוהים, תפילות, קדושה, ורוחניות", # Religion & Faith
    16: "שיר זה עוסק בתשוקה מינית עזה, זיונים, סקס, משיכה גופנית, ופיתוי בלילה", # Sexuality & Desire
    17: "שיר זה עוסק במלחמה, קרבות חזיתיים, ירי מנשק, חיילים פצועים ואויבים", # War & Battle
    18: "שיר זה עוסק בציונות, אהבת פטריוטית לארץ ישראל, שירות בצהל והגנה על המולדת", # Patriotic Songs
    19: "שיר זה עוסק ביום שבת, קידוש, חגי ישראל, מועדים ומסורת יהודית" # Holidays & Shabbat
}

print("Loading embeddings...")
df = pd.read_csv('lyrics_analyzed_full.csv')
test_songs = df[df['title'].isin([
    'אחותי מתחתנת', 'קרון ברכבת', 'שלוש משאלות', 
    'מתוך אפלה', 'חיים של עפרה', 'החומר הכחול'
])]

# Load original DictaBert
print("Loading model...")
model = SentenceTransformer("dicta-il/neodictabert-bilingual-embed", trust_remote_code=True)

print("Encoding Semantic Anchors...")
anchor_texts = list(topic_anchors.values())
anchor_embeddings = model.encode(anchor_texts, convert_to_tensor=True)

print("\n--- RESULTS ---")
for idx, row in test_songs.iterrows():
    song_text = str(row['lyrics'])
    song_emb = model.encode(song_text, convert_to_tensor=True)
    
    # Calculate similarity
    scores = util.cos_sim(song_emb, anchor_embeddings)[0]
    top_score = scores.max().item()
    top_topic = topic_anchors[scores.argmax().item()]
    
    print(f"\nTitle: {row['title']}")
    print(f"Top Semantic Match: {top_topic} (Score: {top_score:.3f})")
