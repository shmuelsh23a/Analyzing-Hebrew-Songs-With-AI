import sys
import json
import re
sys.stdout.reconfigure(encoding='utf-8')

try:
    with open('topics_visualization_kmeans.html', 'r', encoding='utf-8') as f:
        html = f.read()

    # The data is inside window.PLOTLYENV=... 
    # Or just find the large JSON block
    match = re.search(r'Plotly\.newPlot\([^,]*, (\[.*?\]), (\{.*?\}),', html, re.DOTALL)
    if not match:
        print("Could not find Plotly data block.")
        sys.exit(1)
        
    data = json.loads(match.group(1))
    
    unique_topics = {}
    for trace in data:
        if 'hovertext' in trace or 'text' in trace:
            texts = trace.get('hovertext', trace.get('text', []))
            for t in texts:
                if isinstance(t, str) and 'Topic' in t and '<br>' in t:
                    # Parse out
                    t = t.replace('<b>', '').replace('</b>', '').replace('<i>', '').replace('</i>', '')
                    parts = t.split('<br>')
                    topic_name = parts[0].strip()
                    words = []
                    for p in parts[1:]:
                        word = re.sub(r'[\d.\-&#;]+', '', p).strip()
                        if word:
                            words.append(word)
                    
                    if words and topic_name not in unique_topics:
                        unique_topics[topic_name] = f"{topic_name}: {', '.join(words[:10])}"
    
    topics = list(unique_topics.values())
    topics.sort(key=lambda x: int(re.search(r'\d+', x).group()) if re.search(r'\d+', x) else 0)
    
    print("\n--- KEYBERT SEMANTIC TOPICS ---")
    for t in topics:
        print(t)
        
except Exception as e:
    print(f"Error: {e}")
