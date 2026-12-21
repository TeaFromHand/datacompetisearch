import time
import os
import sqlite3
import json
import requests
import feedparser
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")
GOOGLE_ALERTS_RSS = os.getenv("GOOGLE_ALERTS_RSS")

DB_PATH = "competitions.db"
client = genai.Client(api_key=GEMINI_API_KEY)


# ---------- 1. SQLite: Chống trùng lặp ----------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS seen_urls (
            url TEXT PRIMARY KEY,
            title TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    return conn


def is_seen(conn, url: str) -> bool:
    cur = conn.execute("SELECT 1 FROM seen_urls WHERE url = ?", (url,))
    return cur.fetchone() is not None


def mark_seen(conn, url: str, title: str):
    conn.execute(
        "INSERT OR IGNORE INTO seen_urls (url, title) VALUES (?, ?)",
        (url, title),
    )
    conn.commit()


# ---------- 2. Nguồn thu thập (RSS + Serper) ----------
def fetch_from_google_alerts(rss_urls_str: str) -> list[dict]:
    if not rss_urls_str:
        return []
    items = []
    # Tách chuỗi theo dấu phẩy để lấy danh sách tất cả các link RSS
    urls = [u.strip() for u in rss_urls_str.split(",") if u.strip()]
    for rss_url in urls:
        feed = feedparser.parse(rss_url)
        for entry in feed.entries:
            items.append({
                "title": entry.get("title", ""),
                "url": entry.get("link", ""),
                "snippet": entry.get("summary", ""),
                "source": "Google Alerts RSS",
            })
    return items


def fetch_from_serper(queries: list[str]) -> list[dict]:
    if not SERPER_API_KEY:
        return []
    items = []
    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    for q in queries:
        payload = {
            "q": q,
            "gl": "vn",
            "hl": "vi",
            "tbs": "qdr:m",  # Chỉ lấy kết quả trong 1 tháng gần nhất
            "num": 10,
        }
        resp = requests.post(
            "https://google.serper.dev/search",
            headers=headers,
            json=payload,
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"[Serper] Lỗi {resp.status_code} với query '{q}': {resp.text}")
            continue
        data = resp.json()
        for r in data.get("organic", []):
            items.append({
                "title": r.get("title", ""),
                "url": r.get("link", ""),
                "snippet": r.get("snippet", ""),
                "source": "Serper Search",
            })
    return items


# ---------- 3. Gemini API: Lọc & Tóm tắt ----------
def analyze_with_gemini(item: dict) -> dict | None:
    prompt = f"""
Bạn là trợ lý săn cuộc thi Data Science, AI, Machine Learning, Hackathon tại Việt Nam.
Hãy phân tích thông tin bài viết sau:
- Tiêu đề: {item['title']}
- Mô tả ngắn: {item['snippet']}
- Link: {item['url']}

Trả về JSON duy nhất với các trường:
- "is_relevant": boolean (true nếu đây thực sự là cuộc thi/hackathon về Data/AI/Tech tại Việt Nam hoặc cho sinh viên/dev Việt Nam; false nếu là tin tức chung, bài PR khóa học, hoặc cuộc thi đã kết thúc từ lâu).
- "name": string (Tên cuộc thi ngắn gọn).
- "deadline": string (Hạn đăng ký nếu có trong mô tả, nếu không ghi "Chưa rõ trong snippet").
- "summary": string (Tóm tắt 1-2 câu về nội dung/đối tượng/giải thưởng).
"""
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        result = json.loads(response.text)
        # Nếu Gemini trả về dạng list [{...}] thì lấy phần tử đầu tiên
        if isinstance(result, list):
            result = result[0] if result else None
        # Nếu vẫn không phải dict thì bỏ qua an toàn
        if not isinstance(result, dict):
            return None
        return result
    except Exception as e:
        print(f"[Gemini] Lỗi phân tích '{item['title']}': {e}")
        return None


# ---------- 4. Telegram Bot: Gửi thông báo ----------
def send_telegram_message(text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": False,
    }
    resp = requests.post(url, json=payload, timeout=15)
    if resp.status_code != 200:
        print(f"[Telegram] Lỗi gửi tin: {resp.text}")


# ---------- Main Pipeline ----------
def main():
    conn = init_db()

    # Bạn có thể tùy chỉnh từ khóa tìm kiếm tại đây
    queries = [
        'cuộc thi "AI" OR "Data" OR "Hackathon" Việt Nam',
        'hackathon AI Data Science Vietnam 2026 2027',
    ]

    raw_items = []
    raw_items.extend(fetch_from_google_alerts(GOOGLE_ALERTS_RSS))
    raw_items.extend(fetch_from_serper(queries))

    print(f"Đã thu thập {len(raw_items)} kết quả thô.")

    new_count = 0
    for item in raw_items:
        url = item["url"]
        if not url or is_seen(conn, url):
            continue

        analysis = analyze_with_gemini(item)
        time.sleep(5)  # Nghỉ 5 giây để không vượt giới hạn 15 request/phút của Free Tier

        if not analysis:
            continue

        mark_seen(conn, url, item["title"])

        if not analysis.get("is_relevant"):
            continue

        msg = (
            f"🏆 <b>{analysis.get('name', item['title'])}</b>\n"
            f"⏰ <b>Hạn đăng ký:</b> {analysis.get('deadline', 'Chưa rõ')}\n"
            f"📝 <b>Tóm tắt:</b> {analysis.get('summary', '')}\n"
            f"🔎 <i>Nguồn: {item['source']}</i>\n"
            f"🔗 <a href=\"{url}\">Xem chi tiết & đăng ký</a>"
        )
        send_telegram_message(msg)
        new_count += 1

    print(f"Hoàn tất! Đã gửi {new_count} cuộc thi mới về Telegram.")
    conn.close()

    rss_items = fetch_from_google_alerts(GOOGLE_ALERTS_RSS)
    serper_items = fetch_from_serper(queries)
    print(f"[Debug] RSS: {len(rss_items)} | Serper: {len(serper_items)}")

    raw_items = rss_items + serper_items


if __name__ == "__main__":
    main()
