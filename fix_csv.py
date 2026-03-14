import csv
import os

INPUT_FILE = os.path.join(os.path.expanduser('~'), 'Downloads', 'clean_lyrics.csv')
OUTPUT_FILE = os.path.join(os.path.expanduser('~'), 'Downloads', 'clean_lyrics_fixed.csv')

def fix_csv():
    print("Reading and fixing newlines in the CSV...")
    with open(INPUT_FILE, 'r', encoding='utf-8-sig') as infile:
        reader = csv.DictReader(infile)
        rows = list(reader)
        
        for row in rows:
            if row.get('lyrics'):
                # Replace newlines with spaces so Excel/programs don't break
                row['lyrics'] = row['lyrics'].replace('\n', ' ').replace('\r', ' ')

    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8-sig') as outfile:
        writer = csv.DictWriter(outfile, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("Done! Trying to replace old file with fixed file...")
    try:
        os.replace(OUTPUT_FILE, INPUT_FILE)
        print("Successfully overwrote clean_lyrics.csv with fixed format.")
    except Exception as e:
        print(f"Could not replace file automatically: {e}")
        print(f"The fixed file is available at: {OUTPUT_FILE}")

if __name__ == "__main__":
    fix_csv()
