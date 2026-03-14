import re

keyword_lists = [
    ["אהבה", "זוגיות", "רומנטיקה", "חיבוק", "נשיקה", "התאהבות", "ללב"], # Love and romance
    ["פרידה", "דמעות", "כאב לב", "עזיבה", "לעזוב", "סוף", "שברון", "נפרדנו"], # Breakup and heartbreak
    ["חברות", "ידידות", "חבר", "אחי", "נאמנות", "יחד", "ברית"], # Friendship 
    ["בגידה", "שקר", "חוסר אמון", "אכזבה", "עזבת", "בגדת", "בוגד"], # Betrayal and infidelity
    ["כאב", "סבל", "עצב", "קושי", "פצע", "בוכה", "חושך", "דיכאון"], # Pain and emotional suffering
    ["נוסטלגיה", "ילדות", "עבר", "התבגרות", "זיכרונות", "נעורים", "פעם", "שכונה"], # Nostalgia and growing up
    ["הורים", "משפחה", "אמא", "אבא", "ילדי", "ילדים", "סבא", "סבתא", "בית", "אחים", "אחיות"], # Parents and family
    ["אבל", "שכול", "מוות", "קבר", "הספד", "פרידה אחרונה", "יזכור", "אובדן", "מת"], # Mortality, bereavement and memorial
    ["כעס", "מרד", "זעם", "תסכול", "צעקה", "לשבור", "צדק"], # Anger and rebellion
    ["סמים", "אלכוהול", "שתייה", "שיכור", "היי", "בקבוק", "לברוח", "עשן", "סטלה"], # Substance use and alcohol
    ["חלומות", "שאיפות", "מטרה", "הצלחה", "תקווה", "עתיד", "כוכבים"], # Aspirations and dreams
    ["חוסן", "העצמה", "כוח", "ניצחון", "לוותר", "לקום", "להמשיך", "עמידה"], # Resilience and empowerment
    ["עושר", "חומרנות", "כסף", "זהב", "יוקרה", "מותגים", "טיסות", "קלף", "רכב"], # Wealth, fame, and materialism
    ["מסיבות", "ריקודים", "מועדון", "חגיגה", "רחבה", "דיג'יי", "כיף", "לרקוד"], # Partying and escapism
    ["פוליטיקה", "ביקורת", "חברה", "ממשלה", "חדשות", "שוויון", "עניים", "עולם דפוק"], # Politics and social commentary
    ["דת", "אמונה", "רוחניות", "אלוהים", "תפילה", "שמיים", "תורה", "קדוש", "יי", "אדון"], # Religion, faith, and spirituality
    ["מיניות", "זיונים", "סקס", "מין", "תשוקה", "פיתוי", "גוף", "מגע", "לילה", "משיכה", "יצר", "אש"], # Sexuality and desire
    ["מלחמה", "קרב", "נשק", "אויב", "דם", "חזית", "פחד", "גייס", "חיילים"], # War and battle
    ["ציונות", "מולדת", "ארצי", "מולדתי", "צהל", "אהבת הארץ", "צבא", "ארץ ישראל", "דגל", "חייל", "מדינה"], # Patriotic songs
    ["שבת", "חגים", "מועדים", "קודש", "קידוש", "מסורת", "חופה", "שמחה יהודית", "ניגון"] # Holidays and Shabbat
]

names = [
    "Love & Romance", "Breakup & Heartbreak", "Friendship", "Betrayal & Infidelity",
    "Pain & Emotional Suffering", "Nostalgia & Growing Up", "Parents & Family",
    "Mortality, Bereavement & Memorial", "Anger & Rebellion", "Substance Use & Alcohol",
    "Aspirations & Dreams", "Resilience & Empowerment", "Wealth, Fame & Materialism",
    "Partying & Escapism", "Politics & Social Commentary", "Religion & Faith",
    "Sexuality & Desire", "War & Battle", "Patriotic Songs", "Holidays & Shabbat"
]

import pandas as pd
df = pd.read_csv('clean_lyrics.csv').sample(30, random_state=42)

for idx, row in df.iterrows():
    lyrics = str(row['lyrics'])
    scores = []
    
    for i, keywords in enumerate(keyword_lists):
        score = sum(len(re.findall(rf"\b{kw}\b", lyrics)) for kw in keywords)
        scores.append((score, i))
    
    scores.sort(reverse=True)
    if scores[0][0] > 0:
        print(f"\nLyrics: {lyrics[:100]}...")
        print(f" -> {names[scores[0][1]]} (Score: {scores[0][0]})")
        if scores[1][0] > 0:
            print(f" -> {names[scores[1][1]]} (Score: {scores[1][0]})")
