import time
import sys
import os
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

# Force UTF-8 output
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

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

def main():
    driver = init_driver()
    try:
        # Test Case: Letter 'Bet' (encoded), Page 2
        # 'ב' encoded is %D7%91
        letter_char = "%D7%91" 
        page = 2
        
        base_servlet = "https://shironet.mako.co.il/servlet/com.dic.shironet.site.index.servletGetPerformersIndexPrefix"
        url = f"{base_servlet}?lang=1&prefix={letter_char}&sort=popular&page={page}"
        
        print(f"Testing URL: {url}")
        driver.get(url)
        time.sleep(5) 
        
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        
        # Save HTML for inspection
        with open("test_page_2_bet.html", "w", encoding="utf-8") as f:
            f.write(soup.prettify())
        print("Saved HTML to test_page_2_bet.html")

        # Try to find artists using the relaxed selector
        artists = []
        anchors = soup.find_all('a', href=True)
        for a in anchors:
            href = a['href']
            if 'prfid=' in href:
                name = a.text.strip()
                if name:
                    artists.append(name)
        
        artists = list(set(artists))
        print(f"Found {len(artists)} unique artists:")
        for name in artists[:10]:
            print(f" - {name}")
        if len(artists) > 10:
            print(f" ... and {len(artists)-10} more.")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        driver.quit()

if __name__ == "__main__":
    main()
