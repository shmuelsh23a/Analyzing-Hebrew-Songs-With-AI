import time
import random
import sys
import csv
import os
import datetime
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import urllib.parse
import re
import json

# Force UTF-8 output for Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# Constants
OUTPUT_FILE = os.path.join(os.path.expanduser('~'), 'Downloads', 'raw_lyrics.csv')
BASE_URL = "https://shironet.mako.co.il"
INDEX_URL_TEMPLATE = "https://shironet.mako.co.il/html/indexes/performers/heb_{}_popular.html"
CHECKPOINT_FILE = "crawler_checkpoint.json"
COMPLETED_ARTISTS_FILE = "completed_artists.txt"
MAX_PAGES_PER_LETTER = 200 # Safety limit to prevent infinite loops

# Hebrew letters list (Aleph to Tav) - URL Encoded
HEBREW_LETTERS = [
    '%D7%90', '%D7%91', '%D7%92', '%D7%93', '%D7%94', '%D7%95', '%D7%96', '%D7%97', '%D7%98', '%D7%99', 
    '%D7%9B', '%D7%9C', '%D7%9E', '%D7%A0', '%D7%A1', '%D7%A2', '%D7%A4', '%D7%A6', '%D7%A7', 
    '%D7%A8', '%D7%A9', '%D7%AA'
]

class ShironetCrawler:
    def __init__(self):
        self.driver = self._init_driver()
        self.visited_urls = self._load_history()
        self.session_start_time = time.time()
        self.session_songs_count = 0
        self.setup_csv()

    def _init_driver(self):
        print("Initializing Selenium Driver...")
        options = Options()
        # options.add_argument("--headless") 
        options.add_argument("--disable-blink-features=AutomationControlled") 
        options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option('useAutomationExtension', False)
        
        driver = webdriver.Chrome(options=options)
        driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        return driver

    def setup_csv(self):
        """Initialize CSV if it doesn't exist."""
        if not os.path.exists(OUTPUT_FILE):
            with open(OUTPUT_FILE, mode='w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(['artist', 'title', 'lyrics', 'url'])

    def _load_history(self):
        urls = set()
        if os.path.exists(OUTPUT_FILE):
            try:
                with open(OUTPUT_FILE, mode='r', encoding='utf-8-sig') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if 'url' in row and row['url']:
                            urls.add(row['url'].strip())
            except Exception as e:
                print(f"Error loading history: {e}")
        print(f"Loaded {len(urls)} songs from history.")
        return urls

    def clean_string(self, text):
        if not text:
            return ""
        # Strip null bytes and other control chars that cause [Errno 22] on Windows
        text = str(text).replace('\x00', '')
        text = re.sub(r'[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        return text.strip()

    def append_to_csv(self, data):
        try:
            artist = self.clean_string(data.get('artist', ''))
            title = self.clean_string(data.get('title', ''))
            lyrics = data.get('lyrics', '') # Lyrics are already cleaned in scrape_song
            url = self.clean_string(data.get('url', ''))
            
            with open(OUTPUT_FILE, mode='a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow([artist, title, lyrics, url])
            self.visited_urls.add(data['url'])
            self.session_songs_count += 1
        except Exception as e:
            print(f"Error saving to CSV: {e} | Artist: {data.get('artist')} | Title: {data.get('title')} | URL: {data.get('url')}")

    def clean_hebrew_text(self, text):
        if not text:
            return ""
        # Reuse clean_string to strip control chars
        text = self.clean_string(text)
        text = text.replace("/", "\n")
        text = " ".join(text.split())
        return text

    def get_artists_from_index(self, index_id):
        url = INDEX_URL_TEMPLATE.format(index_id)
        # No print here to keep console clean, main loop handles it
        try:
            self.driver.get(url)
            time.sleep(random.uniform(2, 4))
            
            soup = BeautifulSoup(self.driver.page_source, 'html.parser')
            artist_links = []
            
            anchors = soup.find_all('a', class_='index_link', href=True)
            for a in anchors:
                href = a['href']
                if 'prfid=' in href:
                    full_url = href if href.startswith("http") else BASE_URL + href
                    name = a.text.strip()
                    artist_links.append((name, full_url))
            
            return list(set(artist_links))

        except Exception as e:
            print(f"Error scanning index {index_id}: {e}")
            return []

    def get_artist_songs(self, artist_url):
        all_song_links = set()
        
        # Parse the artist_url to extract prfid
        parsed_url = urllib.parse.urlparse(artist_url)
        query_params = urllib.parse.parse_qs(parsed_url.query)
        
        prfid = query_params.get('prfid', [None])[0]
        if not prfid:
             print(f"    Error: Could not extract prfid from {artist_url}")
             return []

        # Iterate through pages (safety limit of 30 pages)
        for page in range(1, 40):
            # Construct URL according to user scheme: 
            # https://shironet.mako.co.il/artist?lang=1&prfid=<id>&type=works&page=<number>
            params = {
                'lang': '1',
                'prfid': prfid,
                'type': 'works',
                'page': str(page)
            }
            query_string = urllib.parse.urlencode(params)
            page_url = f"{BASE_URL}/artist?{query_string}"
            
            try:
                self.driver.get(page_url)
                time.sleep(random.uniform(3, 6))
                
                # Check for redirect to generic page (indicates invalid page or end of list)
                if "אמנים ישראלים" in self.driver.title and "prfid" in page_url:
                     break 

                soup = BeautifulSoup(self.driver.page_source, 'html.parser')
                current_page_songs = set()
                
                anchors = soup.find_all('a', href=True)
                for a in anchors:
                    href = a['href']
                    if 'type=lyrics' in href and 'wrkid=' in href:
                        full_url = href if href.startswith("http") else BASE_URL + href
                        
                        # FORCE lang=1 in the URL
                        # Sometimes the site links to lang=2 (English), we want to force Hebrew
                        parsed = urllib.parse.urlparse(full_url)
                        qs = urllib.parse.parse_qs(parsed.query)
                        qs['lang'] = ['1'] # Force lang=1
                        
                        new_query = urllib.parse.urlencode(qs, doseq=True)
                        forced_url = urllib.parse.urlunparse(parsed._replace(query=new_query))
                        
                        current_page_songs.add(forced_url)
                
                if not current_page_songs:
                    break # No songs found
                
                # Check if we found any NEW songs (avoid infinite loops if page doesn't change)
                new_songs = current_page_songs - all_song_links
                if not new_songs:
                    break 
                
                all_song_links.update(new_songs)
                # print(f"    Page {page}: Found {len(new_songs)} new songs") # Debug
                
            except Exception as e:
                print(f"    Error getting artist songs (page {page}): {e}")
                break
                
        return list(all_song_links)

    def _contains_hebrew(self, text):
        """Check if text contains Hebrew characters."""
        return bool(re.search(r'[\u0590-\u05FF]', text))

    def scrape_song(self, url, artist_name="Unknown"):
        if url in self.visited_urls:
            return None # Skip silently

        try:
            self.driver.get(url)
            
            # Wait for content
            try:
                WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located((By.CLASS_NAME, "artist_lyrics_text"))
                )
            except:
                return None

            time.sleep(random.uniform(1, 3)) 

            soup = BeautifulSoup(self.driver.page_source, 'html.parser')
            
            title_elem = soup.find('h1', class_='artist_song_name_txt')
            title = title_elem.text.strip() if title_elem else "Unknown Title"
            
            lyrics_elem = soup.find('span', class_='artist_lyrics_text')
            lyrics = ""
            if lyrics_elem:
                for br in lyrics_elem.find_all("br"):
                    br.replace_with("\n")
                lyrics = lyrics_elem.get_text()
                lyrics = self.clean_hebrew_text(lyrics)
            
            if not lyrics:
                return None
                
            # Filter out non-Hebrew songs
            if not self._contains_hebrew(lyrics):
                # print(f"   (Skipping non-Hebrew song: {title})")
                return None
            
            return {
                "artist": artist_name,
                "title": title,
                "lyrics": lyrics,
                "url": url
            }

        except Exception as e:
            return None

    def close(self):
        if self.driver:
            self.driver.quit()

    def print_progress(self, letter, page, artist_current, artist_total, artist_name):
        elapsed_seconds = time.time() - self.session_start_time
        elapsed_str = str(datetime.timedelta(seconds=int(elapsed_seconds)))
        
        # Calculate speed (songs per minute)
        spm = 0
        if elapsed_seconds > 0:
            spm = (self.session_songs_count / elapsed_seconds) * 60
            
        total_stored = len(self.visited_urls)
        
        # Clear line (works on some terminals) or just print newline
        # Using a structured status line
        print(f"[{elapsed_str}] Letter '{letter}' Page {page} | Artist {artist_current}/{artist_total}: {artist_name} | Total Songs: {total_stored} (+{self.session_songs_count} this run) | Speed: {spm:.1f} songs/min")



    def get_artists_from_letter_page(self, letter_index, letter_char, page):
        # Page 1: Static HTML file (e.g., heb_0_popular.html)
        if page == 1:
            url = INDEX_URL_TEMPLATE.format(letter_index)
        else:
            # Page 2+: Dynamic Servlet (e.g., ...servletGetPerformersIndexPrefix?...)
            base_servlet = "https://shironet.mako.co.il/servlet/com.dic.shironet.site.index.servletGetPerformersIndexPrefix"
            # Manual construction to avoid double-encoding of the prefix (which is already encoded in HEBREW_LETTERS)
            url = f"{base_servlet}?lang=1&prefix={letter_char}&sort=popular&page={page}"
        
        # Retry loop
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self.driver.get(url)
                time.sleep(random.uniform(3, 10))
                
                soup = BeautifulSoup(self.driver.page_source, 'html.parser')
                
                # Check for "Site Unavailable" or very short content which indicates a block/timeout
                # A valid page should have a reasonable length or specific elements
                if len(soup.text) < 500: 
                    print(f"    [Warning] Page content too short (blocked?), retrying {attempt+1}/{max_retries}...")
                    time.sleep(10) # Longer wait on potential block
                    continue

                # DEBUG: Save the HTML of the first dynamic page (Page 2) to check structure
                if page == 2 and not os.path.exists("debug_index_page_2.html"):
                    with open("debug_index_page_2.html", "w", encoding="utf-8") as f:
                        f.write(soup.prettify())
                    print("   [DEBUG] Saved debug_index_page_2.html for inspection.")
                
                artist_links = []
                
                # Relaxed selector: Find ALL links, filter by 'prfid=' in href
                anchors = soup.find_all('a', href=True)
                
                for a in anchors:
                    href = a['href']
                    if 'prfid=' in href:
                        full_url = href if href.startswith("http") else BASE_URL + href
                        name = a.text.strip()
                        # Filter out empty names or irrelevant links (sometimes there are duplicates)
                        if name: 
                            artist_links.append((name, full_url))
                
                # Deduplicate
                return list(set(artist_links))

            except Exception as e:
                print(f"    Error scanning letter {letter_char} (index {letter_index}) page {page} (Attempt {attempt+1}): {e}")
                time.sleep(5)
        
        print(f"    Failed to fetch page {page} after {max_retries} attempts.")
        return None # Return None to indicate ERROR, not empty list

    # ... (get_artist_songs and scrape_song methods remain unchanged) ...

    # ... (get_artist_songs and scrape_song methods remain unchanged) ...

def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'r') as f:
                return json.load(f)
        except:
            pass
    return {"letter_index": 0, "page": 1}

def save_checkpoint(letter_index, page):
    state = {"letter_index": letter_index, "page": page}
    try:
        with open(CHECKPOINT_FILE, 'w') as f:
            json.dump(state, f)
    except Exception as e:
        print(f"Error saving checkpoint: {e}")

def load_completed_artists():
    processed = set()
    if os.path.exists(COMPLETED_ARTISTS_FILE):
        try:
            with open(COMPLETED_ARTISTS_FILE, 'r', encoding='utf-8') as f:
                for line in f:
                    processed.add(line.strip())
        except:
            pass
    return processed

def save_completed_artist(artist_url):
    try:
        with open(COMPLETED_ARTISTS_FILE, 'a', encoding='utf-8') as f:
            f.write(artist_url + "\n")
    except Exception as e:
        print(f"Error saving completed artist: {e}")

def main():
    crawler = ShironetCrawler()
    
    # Load state
    checkpoint = load_checkpoint()
    start_letter_idx = checkpoint.get("letter_index", 0)
    start_page_num = checkpoint.get("page", 1)
    
    completed_artists = load_completed_artists()
    print(f"Resumed state: Letter Index {start_letter_idx}, Page {start_page_num}")
    print(f"Already fully scraped artists: {len(completed_artists)}")

    try:
        print(f"Starting crawl... Resuming from {len(crawler.visited_urls)} songs.")
        
        for i, letter in enumerate(HEBREW_LETTERS):
            # Skip letters we already finished
            if i < start_letter_idx:
                continue
            
            print(f"\n=== Processing Letter: {letter} (Index {i}) ===")
            
            # If resuming this letter, start from saved page. Otherwise start from 1.
            page = start_page_num if i == start_letter_idx else 1
            
            seen_artists_in_letter = set()
            
            while True:
                # Safety check for infinite loops
                if page > MAX_PAGES_PER_LETTER:
                    print(f"  [Safety] Reached max pages ({MAX_PAGES_PER_LETTER}) for letter {letter}. Moving to next.")
                    save_checkpoint(i + 1, 1)
                    break

                print(f"  -- Loading Artist Index Page {page} for '{letter}' --")
                artists = crawler.get_artists_from_letter_page(i, letter, page)
                
                if artists is None:
                     print(f"  [CRITICAL] Failed to load index page {page}. Stopping script to prevent skipping.")
                     # Do NOT save checkpoint here, so we resume from this exact spot next time
                     return # Exit script

                if not artists:
                    # SAFETY CHECK: If Page 1 is empty, something is wrong (blocked/error). 
                    # Do NOT mark as done. Stop script.
                    if page == 1:
                        print(f"  [CRITICAL] No artists found on Page 1 of letter {letter}. This likely means we are blocked or the site is down.")
                        print("  Stopping script to protect checkpoint.")
                        return

                    print(f"  No artists found on page {page}. Moving to next letter.")
                    # Finished this letter, save checkpoint for start of NEXT letter
                    save_checkpoint(i + 1, 1)
                    break
                
                # Filter out artists we've already seen in this letter loop
                new_artists_on_page = []
                for artist in artists:
                    # artist is a tuple: (name, url)
                    if artist[1] not in seen_artists_in_letter:
                        new_artists_on_page.append(artist)
                        seen_artists_in_letter.add(artist[1])
                
                if not new_artists_on_page:
                    print(f"  No NEW artists found on page {page} (all duplicates). Moving to next letter.")
                    save_checkpoint(i + 1, 1)
                    break

                total_artists_page = len(new_artists_on_page)
                print(f"  Found {total_artists_page} new artists on this page.")
                
                for art_idx, (artist_name, artist_url) in enumerate(new_artists_on_page, 1):
                    # CHECK: Have we already scraped this artist?
                    if artist_url in completed_artists:
                        print(f"    Skipping {artist_name} (Already marked as completed)")
                        continue

                    song_urls = crawler.get_artist_songs(artist_url)
                    
                    crawler.print_progress(letter, page, art_idx, total_artists_page, artist_name)
                    
                    new_books_count = 0
                    for url in song_urls:
                        data = crawler.scrape_song(url, artist_name)
                        if data:
                            crawler.append_to_csv(data)
                            new_books_count += 1
                            print(f"   + Saved: {data['title']}")
                    
                    if new_books_count == 0 and len(song_urls) > 0:
                         print(f"   (Skipped {len(song_urls)} already scraped songs)")
                    
                    # Mark artist as done
                    save_completed_artist(artist_url)
                    completed_artists.add(artist_url)
                
                # Finished Page: Checkpoint (i, page + 1)
                save_checkpoint(i, page + 1)
                page += 1

    except KeyboardInterrupt:
        print("\nCrawl stopped by user.")
    finally:
        crawler.close()

if __name__ == "__main__":
    main()
