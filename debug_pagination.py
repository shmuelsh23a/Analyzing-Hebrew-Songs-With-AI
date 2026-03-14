
import time
import sys
import os
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

# Force UTF-8 output
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

BASE_URL = "https://shironet.mako.co.il"

def init_driver():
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

def main():
    driver = init_driver()
    try:
        # Arik Einstein url
        url = "https://shironet.mako.co.il/artist?type=works&lang=1&prfid=166"
        print(f"Navigating to {url}")
        driver.get(url)
        time.sleep(5) # Wait for load
        
        with open("artist_pagination.html", "w", encoding="utf-8") as f:
            f.write(driver.page_source)
        print("Saved page source to artist_pagination.html")
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        driver.quit()

if __name__ == "__main__":
    main()
