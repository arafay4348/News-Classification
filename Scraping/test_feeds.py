import feedparser

FEEDS = {
    "BBC-world":        "https://feeds.bbci.co.uk/news/world/rss.xml",
    "BBC-business":     "https://feeds.bbci.co.uk/news/business/rss.xml",
    "BBC-technology":   "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "BBC-health":       "https://feeds.bbci.co.uk/news/health/rss.xml",
    "BBC-science":      "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "BBC-sport":        "https://feeds.bbci.co.uk/sport/rss.xml",
    "Guardian-world":   "https://www.theguardian.com/world/rss",
    "Guardian-tech":    "https://www.theguardian.com/technology/rss",
    "Guardian-sport":   "https://www.theguardian.com/sport/rss",
    "Guardian-business":"https://www.theguardian.com/business/rss",
    "Guardian-env":     "https://www.theguardian.com/environment/rss",
    "NPR":              "https://feeds.npr.org/1001/rss.xml",
    "DW":               "https://rss.dw.com/rdf/rss-en-all",
    "France24":         "https://www.france24.com/en/rss",
    "Dawn":             "https://www.dawn.com/feeds/home",
    "CNBC":             "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "TheVerge":         "https://www.theverge.com/rss/index.xml",
    "ESPN":             "https://www.espn.com/espn/rss/news",
    "ScienceDaily":     "https://www.sciencedaily.com/rss/all.xml",
        # BBC
    "BBC-uk":            "https://feeds.bbci.co.uk/news/uk/rss.xml",
    "BBC-politics":      "https://feeds.bbci.co.uk/news/politics/rss.xml",
    "BBC-education":     "https://feeds.bbci.co.uk/news/education/rss.xml",
    "BBC-entertainment": "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
    # Guardian
    "Guardian-politics": "https://www.theguardian.com/politics/rss",
    "Guardian-science":  "https://www.theguardian.com/science/rss",
    "Guardian-culture":  "https://www.theguardian.com/culture/rss",
    "Guardian-money":    "https://www.theguardian.com/money/rss",
    "Guardian-football": "https://www.theguardian.com/football/rss",
    "Guardian-usnews":   "https://www.theguardian.com/us-news/rss",
    "Guardian-health":   "https://www.theguardian.com/society/health/rss",
    # NPR (har section ka number alag hai)
    "NPR-world":         "https://feeds.npr.org/1004/rss.xml",
    "NPR-business":      "https://feeds.npr.org/1006/rss.xml",
    "NPR-science":       "https://feeds.npr.org/1007/rss.xml",
    "NPR-politics":      "https://feeds.npr.org/1014/rss.xml",
    "NPR-technology":    "https://feeds.npr.org/1019/rss.xml",
    "NPR-health":        "https://feeds.npr.org/1128/rss.xml",
    # France24
    "France24-business": "https://www.france24.com/en/business/rss",
    "France24-sports":   "https://www.france24.com/en/sport/rss",
    # Dawn
    "Dawn-business":     "https://www.dawn.com/feeds/business",
    "Dawn-sport":        "https://www.dawn.com/feeds/sport",
    "Dawn-world":        "https://www.dawn.com/feeds/world",
}

working, broken = [], []

for name, url in FEEDS.items():
    try:
        f = feedparser.parse(url, agent="Mozilla/5.0")
        count = len(f.entries)
        if count > 0:
            e = f.entries[0]
            # kaunsi fields milti hain?
            fields = [k for k in ("title", "link", "summary", "published", "author") if e.get(k)]
            print(f"OK   {name:18} {count:3} articles | fields: {fields}")
            working.append(name)
        else:
            print(f"FAIL {name:18} 0 articles | status={f.get('status')}")
            broken.append(name)
    except Exception as err:
        print(f"ERR  {name:18} {err}")
        broken.append(name)

print(f"\nWorking: {len(working)} | Broken: {len(broken)}")
print("Broken list:", broken)