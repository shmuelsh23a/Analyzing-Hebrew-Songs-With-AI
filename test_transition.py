import time
import sys
import os
import random
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

# Force UTF-8 output
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

BASE_URL = "https://shironet.mako.co.il"
INDEX_URL_TEMPLATE = "https://shironet.mako.co.il/html/indexes/performers/heb_{}_popular.html"

# Hebrew letters list (Aleph to Tav) - URL Encoded
HEBREW_LETTERS = [
    '%D7%90', '%D7%91', '%D7%92', '%D7%93', '%D7%94', '%D7%95', '%D7%96', '%D7%97', '%D7%98', '%D7%99', 
    '%D7%9B', '%D7%9C', '%D7%9D', '%D7%9E', '%D7%A0', '%D7%A1', '%D7%A2', '%D7%A4', '%D7%A6', '%D7%A7', 
    '%D7%A8', '%D7%A9', '%D7%AA'
]

def init_driver():
    print("Initializing Selenium Driver...")
    options = Options()
    options.add_argument("--disable-blink-features=AutomationControlled") 
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option('useAutomationExtension', False)
    
    driver = webdriver.Chrome(options=options)
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    return driver

def get_artists_from_page(driver, letter_index, letter_char, page):
    page_type = "Static" if page == 1 else "Dynamic"
    print(f"\n--- Testing Letter {letter_index} ('{letter_char}') Page {page} ({page_type}) ---")
    
    if page == 1:
        url = INDEX_URL_TEMPLATE.format(letter_index)
    else:
        # Page 2+: Dynamic Servlet
        base_servlet = "https://shironet.mako.co.il/servlet/com.dic.shironet.site.index.servletGetPerformersIndexPrefix"
        # Manual construction to avoid double-encoding
        url = f"{base_servlet}?lang=1&prefix={letter_char}&sort=popular&page={page}"
    
    print(f"Fetching: {url}")
    
    try:
        driver.get(url)
        time.sleep(3)
        
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        
        # Save HTML for inspection
        filename = f"test_transition_index_{letter_index}_page_{page}.html"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(soup.prettify())
        print(f"Saved HTML to {filename}")

        artist_links = []
        # Relaxed selector: Find ALL links, filter by 'prfid=' in href
        anchors = soup.find_all('a', href=True)
        
        for a in anchors:
            href = a['href']
            if 'prfid=' in href:
                full_url = href if href.startswith("http") else BASE_URL + href
                name = a.text.strip()
                if name: 
                    artist_links.append((name, full_url))
        
        # Deduplicate
        unique_artists = list(set(artist_links))
        print(f"Found {len(unique_artists)} unique artists.")
        return unique_artists

    except Exception as e:
        print(f"Error ({e})")
        return []

def test_letter_transition(driver, letter_idx, letter_name):
    letter_char = HEBREW_LETTERS[letter_idx]
    print(f"\n\n=== TEST CASE: Letter {letter_name} (Index {letter_idx}) ===")
    
    # 1. Fetch Page 1 (Static)
    artists_page_1 = get_artists_from_page(driver, letter_idx, letter_char, 1)
    if artists_page_1:
        print(f"Page 1 Artists (First 3):")
        for name, url in artists_page_1[:3]:
            print(f" - {name}")

    # 2. Fetch Page 2 (Dynamic)
    artists_page_2 = get_artists_from_page(driver, letter_idx, letter_char, 2)
    if artists_page_2:
        print(f"Page 2 Artists (First 3):")
        for name, url in artists_page_2[:3]:
            print(f" - {name}")
            
    # Compare
    names_1 = set([a[0] for a in artists_page_1])
    names_2 = set([a[0] for a in artists_page_2])
    
    intersection = names_1.intersection(names_2)
    print(f"\nOverlap between Page 1 and Page 2: {len(intersection)} artists.")
    
    if len(names_2) == 0:
        print(f"FAILURE: Letter {letter_name} Page 2 returned 0 artists.")
    elif len(intersection) == len(names_2) and len(names_2) > 0:
         print(f"FAILURE: Letter {letter_name} Page 2 artists are identical to Page 1 artists (Pagination stuck).")
    elif len(names_2) > 0:
         print(f"SUCCESS: Letter {letter_name} Page 2 contains different artists than Page 1.")
    else:
         print("UNCERTAIN: Page 2 empty (maybe end of list?)")

def main():
    driver = init_driver()
    try:
        # Test Case 1: Letter 'Aleph' (Index 0)
        test_letter_transition(driver, 0, "Aleph")
        
        # Test Case 2: Letter 'Bet' (Index 1)
        test_letter_transition(driver, 1, "Bet")

    except Exception as e:
        print(f"Fatal Error: {e}")
    finally:
        driver.quit()

if __name__ == "__main__":
    main()
