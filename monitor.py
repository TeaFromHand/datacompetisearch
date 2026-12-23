import os
import re
import sqlite3
import json
import time
import difflib
from datetime import datetime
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
SOCIAL_DOMAINS = (
    "facebook.com",
    "fb.com",
    "linkedin.com",
    "instagram.com",
    "threads.net",
    "x.com",
    "twitter.com",
)
client = genai.Client(api_key=GEMINI_API_KEY)


def is_social_url(url: str) -> bool:
    url_lower = url.lower()
    return any(domain in url_lower for domain in SOCIAL_DOMAINS)


# ---------- 1. SQLite: Chống trùng theo cả URL và Tên cuộc thi ----------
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


def get_seen_names(conn) -> list[tuple[str, str]]:
    cur = conn.execute("SELECT title FROM seen_urls WHERE title LIKE 'NAME::%'")
    entries = []
    for (title,) in cur.fetchall():
        raw = title.replace("NAME::", "", 1)
        norm = "".join(c for c in raw.lower() if c.isalnum())
        entries.append((norm, raw))
    return entries


def is_similar_name(
    norm_name: str,
    raw_name: str,
    seen_entries: list[tuple[str, str]],
    threshold: float = 0.6,
) -> bool:
    if not norm_name:
        return False
    compact_new = raw_name.lower().replace(" ", "")
    words_new = {w.rstrip("s") for w in raw_name.lower().split() if len(w) > 2}

    for old_norm, old_raw in seen_entries:
        compact_old = old_raw.lower().replace(" ", "")
        if len(norm_name) >= 8 and len(old_norm) >= 8:
            if norm_name in old_norm or old_norm in norm_name:
                return True
        if difflib.SequenceMatcher(None, compact_new, compact_old).ratio() >= threshold:
            return True
        words_old = {w.rstrip("s") for w in old_raw.lower().split() if len(w) > 2}
        if words_new and words_old:
            overlap = len(words_new & words_old) / min(len(words_new), len(words_old))
            if overlap >= 0.7:
                return True
    return False


def mark_seen(conn, url: str, title: str):
    conn.execute(
        "INSERT OR IGNORE INTO seen_urls (url, title) VALUES (?, ?)",
        (url, title),
    )
    conn.commit()


# ---------- 2. Nguồn thu thập: RSS + Serper (Đa ngôn ngữ, MXH, Website gốc) ----------
def fetch_from_google_alerts(rss_urls_str: str) -> list[dict]:
    if not rss_urls_str:
        return []
    items = []
    urls = [u.strip() for u in rss_urls_str.split(",") if u.strip()]
    for rss_url in urls:
        feed = feedparser.parse(rss_url)
        for entry in feed.entries:
            items.append({
                "title": entry.get("title", ""),
                "url": entry.get("link", ""),
                "snippet": entry.get("summary", ""),
                "date": entry.get("published", ""),
                "source": "Google Alerts RSS",
            })
    return items


def fetch_from_serper(search_configs: list[dict]) -> list[dict]:
    if not SERPER_API_KEY:
        return []
    items = []
    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    for cfg in search_configs:
        payload = {
            "q": cfg["q"],
            "tbs": "qdr:w",  # Chỉ lấy bài viết/sự kiện trong 7 ngày gần nhất
            "num": 10,
        }
        if cfg.get("gl"):
            payload["gl"] = cfg["gl"]
        if cfg.get("hl"):
            payload["hl"] = cfg["hl"]

        try:
            resp = requests.post(
                "https://google.serper.dev/search",
                headers=headers,
                json=payload,
                timeout=15,
            )
            if resp.status_code != 200:
                print(f"[Serper] Lỗi {resp.status_code} ({cfg['label']}): {resp.text}")
                continue
            data = resp.json()
            for r in data.get("organic", []):
                items.append({
                    "title": r.get("title", ""),
                    "url": r.get("link", ""),
                    "snippet": r.get("snippet", ""),
                    "date": r.get("date", ""),
                    "source": cfg["label"],
                })
        except Exception as e:
            print(f"[Serper] Exception ({cfg['label']}): {e}")
    return items


def find_official_url(comp_name: str, region: str) -> str | None:
    """Từ tên cuộc thi trên MXH, tự tìm link website gốc / nền tảng đăng ký qua Serper."""
    if not SERPER_API_KEY or not comp_name:
        return None

    exclude_social = (
        "-site:facebook.com -site:linkedin.com -site:instagram.com "
        "-site:threads.net -site:x.com -site:twitter.com -site:tiktok.com"
    )
    # Không dùng ngoặc kép cứng quanh comp_name để tránh sót khi tên hơi lệch 1-2 từ
    query = f'{comp_name} (register OR apply OR "đăng ký" OR hackathon OR competition) {exclude_social}'
    payload = {"q": query, "num": 5}
    if region == "VN":
        payload["gl"] = "vn"
        payload["hl"] = "vi"

    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            json=payload,
            timeout=12,
        )
        if resp.status_code != 200:
            return None
        organic = resp.json().get("organic", [])
        if not organic:
            return None

        preferred_hosts = (
            "devpost.com",
            "unstop.com",
            "dorahacks.io",
            "kaggle.com",
            "lu.ma",
            "eventbrite.com",
        )
        for r in organic:
            link = r.get("link", "")
            if any(h in link.lower() for h in preferred_hosts):
                return link

        for r in organic:
            link = r.get("link", "")
            if link and not is_social_url(link):
                return link
    except Exception as e:
        print(f"[Find Official URL] Lỗi tìm link gốc cho {comp_name}: {e}")
    return None


def fetch_clean_page_text(url: str) -> str:
    """Đọc nội dung trang web (hỗ trợ cả web JS/SPA bằng Jina Reader, dự phòng requests thường)."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    # Cách 1: Jina Reader (render được JavaScript, trả về Markdown sạch)
    try:
        jina_resp = requests.get(f"https://r.jina.ai/{url}", headers=headers, timeout=15)
        if jina_resp.status_code == 200 and len(jina_resp.text.strip()) > 150:
            return jina_resp.text.strip()[:15000]
    except Exception as e:
        print(f"[Jina Reader] Fallback sang requests thường cho {url}: {e}")

    # Cách 2: Dự phòng tải HTML trực tiếp
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code != 200:
            return ""
        text = re.sub(r"<(script|style).*?>.*?</\1>", " ", resp.text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:15000]
    except Exception as e:
        print(f"[Direct Fetch] Không đọc được {url}: {e}")
        return ""


# ---------- 3. Gemini Batching + Đọc sâu trang gốc ----------
def analyze_batch_with_gemini(items: list[dict]) -> list[dict] | None:
    if not items:
        return []

    today_str = datetime.now().strftime("%Y-%m-%d")
    current_year = datetime.now().year
    articles_text = ""
    for i, item in enumerate(items):
        articles_text += (
            f"[{i}] Nguồn: {item['source']}\n"
            f"    Ngày đăng (ước tính): {item.get('date') or 'Không rõ'}\n"
            f"    Tiêu đề: {item['title']}\n"
            f"    Mô tả: {item['snippet']}\n"
            f"    Link: {item['url']}\n"
        )

    prompt = f"""
Hôm nay là ngày {today_str}.
Bạn là trợ lý săn cuộc thi Data Science, AI, Machine Learning, Hackathon tại Việt Nam hoặc khu vực/quốc tế (online hoặc Đông Nam Á) DÀNH CHO SINH VIÊN ĐẠI HỌC, NGƯỜI ĐI LÀM HOẶC DEV.
Đầu vào có thể bằng BẤT KỲ ngôn ngữ nào (Việt, Anh, Malay, Trung, Nhật...).

Hãy đọc {len(items)} kết quả dưới đây và CHỈ CHỌN các cuộc thi ĐANG MỞ ĐƠN hoặc SẮP DIỄN RA:
- Ưu tiên cao nhất: Link website chính thức của cuộc thi, nền tảng (Devpost, Kaggle, Unstop, DoraHacks), hoặc bài đăng mở đơn trên Facebook/LinkedIn.
- Nếu trong danh sách có NHIỀU BÀI viết về CÙNG 1 CUỘC THI, CHỈ CHỌN DUY NHẤT 1 bài tốt nhất (ưu tiên: Website gốc/Nền tảng > Bài đăng MXH > Tin báo chí).
- CHÚ Ý `Ngày đăng (ước tính)`:
  * Nếu bài đăng ghi tương đối như "còn 1 ngày", "last day", "closing tomorrow" nhưng `Ngày đăng (ước tính)` là từ vài ngày trước (ví dụ 3-5 days ago) khiến hạn thực tế đã rơi vào trước ngày {today_str}, hãy LOẠI BỎ.
  * Nếu `Ngày đăng (ước tính)` cho thấy bài viết quá cũ hoặc đã qua hạn thì LOẠI BỎ.
- LOẠI BỎ hoàn toàn:
  * Cuộc thi CHỈ dành cho học sinh phổ thông (tiểu học, THCS, THPT, lớp 1-12, high school, K-12, kids, teen, junior).
  * Tin tổng kết, trao giải, vinh danh, thí sinh thắng giải, bài viết về cuộc thi đã kết thúc.
  * Tin tức công nghệ chung, PR khóa học, hợp tác doanh nghiệp, cuộc thi không liên quan Data/AI.
  * Cuộc thi có hạn đăng ký trước ngày {today_str}.

Danh sách:
{articles_text}

Trả về JSON array (mảng JSON) chỉ gồm các mục phù hợp. Mọi nội dung mô tả phải DỊCH SANG TIẾNG VIỆT. Mỗi phần tử gồm:
- "index": số nguyên (chỉ số [i])
- "name": ưu tiên giữ nguyên tên tiếng Anh chính thức đầy đủ của cuộc thi (không tự rút gọn hay dịch sang tiếng Việt)
- "region": ghi "VN" nếu cuộc thi tổ chức tại Việt Nam hoặc dành riêng cho sinh viên/dev Việt Nam; ghi "INTL" nếu là cuộc thi quốc tế/khu vực (Devpost, Unstop, DoraHacks, Malaysia, Singapore, online global...)
- "type": ghi ngắn gọn 1 trong các nhãn: "Website gốc / Nền tảng", "Bài đăng MXH", hoặc "Tin báo chí"
- "deadline": hạn đăng ký tính theo ngày dương lịch nếu xác định được (dựa cả vào mô tả và ngày đăng ước tính), không rõ thì ghi "Chưa rõ"
- "deadline_iso": quy đổi hạn đăng ký sang định dạng YYYY-MM-DD (nếu bài chỉ ghi ngày/tháng như "12/12" không ghi năm thì mặc định hiểu là năm {current_year}). Nếu thực sự không có thông tin ngày tháng thì trả về null.
- "summary": tóm tắt 1-2 câu bằng tiếng Việt (quy mô, đối tượng, giải thưởng nếu có)

Nếu không có mục nào phù hợp, trả về [].
"""

    for attempt in range(3):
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
            return result if isinstance(result, list) else []
        except Exception as e:
            print(f"[Gemini Batch] Lỗi lần {attempt + 1}: {e}")
            if "503" in str(e) or "UNAVAILABLE" in str(e) or "429" in str(e):
                time.sleep(5 * (attempt + 1))
            else:
                return None
    return None


def enrich_from_official_url(url: str, comp_name: str, today_str: str) -> dict:
    """Đọc sâu trang gốc (kể cả web JS) để xác minh khớp cuộc thi, lấy hạn đăng ký chính xác và tóm tắt đầy đủ."""
    if is_social_url(url):
        return {"is_match": False}

    text = fetch_clean_page_text(url)
    if len(text) < 100:
        return {"is_match": False}

    prompt = f"""
Hôm nay là ngày {today_str}.
Đây là nội dung trích từ trang web {url} để đối chiếu cho cuộc thi "{comp_name}":
\"\"\"
{text}
\"\"\"

Hãy kiểm tra kỹ toàn bộ nội dung (đặc biệt các mục Timeline, Schedule, Registration Deadline, Submission Deadline, Hạn đăng ký, Hạn nộp bài) và trả về JSON object gồm:
- "is_match": true nếu trang web này thực sự là trang thông tin/đăng ký của đúng cuộc thi "{comp_name}"; false nếu là trang không liên quan.
- "is_open": false nếu trang ghi đã đóng đơn, đã kết thúc, đã trao giải, hoặc hạn đăng ký/nộp bài cuối cùng trước ngày {today_str}. Trả về true nếu còn mở đơn hoặc không đủ thông tin khẳng định đã đóng.
- "deadline": hạn đăng ký (hoặc hạn nộp bài nếu không tách riêng) ghi rõ ngày/tháng/năm bằng tiếng Việt. Nếu thực sự không có bất kỳ mốc ngày nào trên trang thì mới ghi "Chưa rõ".
- "deadline_iso": quy đổi hạn đăng ký sang định dạng YYYY-MM-DD (nếu không rõ trả về null)
- "summary": tóm tắt đầy đủ trong 2-3 câu bằng tiếng Việt (nêu rõ: đối tượng tham gia, hình thức online/offline, chủ đề chính, giải thưởng nếu có). Nếu trang không có thêm thông tin hữu ích thì trả về null.
"""
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        data = json.loads(response.text)
        return data if isinstance(data, dict) else {"is_match": False}
    except Exception as e:
        print(f"[Enrich URL] Lỗi Gemini cho {url}: {e}")
        return {"is_match": False}


# ---------- 4. Telegram Bot ----------
def send_telegram_message(text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": False,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code != 200:
            print(f"[Telegram] Lỗi gửi tin: {resp.text}")
    except Exception as e:
        print(f"[Telegram] Exception: {e}")


# ---------- Main Pipeline ----------
def main():
    conn = init_db()
    today_str = datetime.now().strftime("%Y-%m-%d")

    search_configs = [
        # 1. Website gốc / trang sự kiện tại Việt Nam
        {
            "label": "Website (VN)",
            "q": '("cuộc thi" OR "hackathon") ("AI" OR "Data Science" OR "Phân tích dữ liệu") ("đăng ký" OR "mở đơn") "Việt Nam" -"tiểu học" -"THCS" -"THPT" -"học sinh"',
            "gl": "vn",
            "hl": "vi",
        },
        # 2. Bài đăng MXH tiếng Việt (Facebook)
        {
            "label": "Facebook (VN)",
            "q": 'site:facebook.com ("cuộc thi" OR "hackathon") ("AI" OR "Data") ("mở đơn" OR "đăng ký") -"tiểu học" -"THCS" -"THPT" -"học sinh" -"lớp 12"',
            "gl": "vn",
            "hl": "vi",
        },
        # 3. LinkedIn (Việt Nam & Đông Nam Á)
        {
            "label": "LinkedIn",
            "q": 'site:linkedin.com/posts ("hackathon" OR "AI competition" OR "data challenge") ("Vietnam" OR "Southeast Asia" OR "online") ("register" OR "apply")',
        },
        # 4. Nền tảng quốc tế (Devpost, Unstop, DoraHacks)
        {
            "label": "Devpost / Nền tảng",
            "q": '(site:devpost.com OR site:unstop.com OR site:dorahacks.io) ("AI" OR "Data Science" OR "Machine Learning") hackathon',
        },
        # 5. Cuộc thi khu vực Đông Nam Á / Quốc tế
        {
            "label": "Quốc tế / SEA",
            "q": '("AI hackathon" OR "data science competition") ("Malaysia" OR "Singapore" OR "Vietnam" OR "global" OR "online") ("register" OR "deadline")',
        },
    ]

    rss_items = fetch_from_google_alerts(GOOGLE_ALERTS_RSS)
    serper_items = fetch_from_serper(search_configs)
    print(f"[Debug] RSS: {len(rss_items)} | Serper: {len(serper_items)}")

    raw_items = serper_items + rss_items

    # Lọc trùng URL trong cùng 1 lần chạy và bỏ qua URL đã lưu trong DB
    seen_in_run = set()
    candidates = []
    for item in raw_items:
        url = item["url"]
        if not url or url in seen_in_run or is_seen(conn, url):
            continue
        seen_in_run.add(url)
        candidates.append(item)

    print(f"Còn {len(candidates)} bài mới cần AI phân tích.")

    vn_results = []
    intl_results = []
    sent_names_in_run = set()
    seen_names_db = get_seen_names(conn)
    BATCH_SIZE = 20

    for i in range(0, len(candidates), BATCH_SIZE):
        batch = candidates[i:i + BATCH_SIZE]
        selected = analyze_batch_with_gemini(batch)
        if selected is None:
            print("[Warning] Bỏ qua đánh dấu DB cho lô này để lần sau quét lại.")
            continue

        for item in batch:
            mark_seen(conn, item["url"], item["title"])

        for res in selected:
            if not isinstance(res, dict):
                continue
            idx = res.get("index")
            if idx is None or not isinstance(idx, int) or not (0 <= idx < len(batch)):
                continue

            item = batch[idx]
            comp_name = res.get("name", item["title"]).strip()
            norm_name = "".join(c for c in comp_name.lower() if c.isalnum())
            deadline_iso = res.get("deadline_iso")

            print(
                f"[AI] {comp_name} | region={res.get('region')} | "
                f"date={item.get('date')} | deadline={res.get('deadline')} | iso={deadline_iso}"
            )

            # Chặn cứng các cuộc thi đã quá hạn đăng ký
            if deadline_iso and isinstance(deadline_iso, str) and len(deadline_iso) == 10:
                if deadline_iso < today_str:
                    print(f"[Skip hết hạn] {comp_name} ({deadline_iso})")
                    continue

            # Chống trùng mờ theo tên cả trong lần chạy này lẫn các lần chạy trước
            if is_similar_name(norm_name, comp_name, list(sent_names_in_run) + seen_names_db):
                print(f"[Skip trùng tên] {comp_name}")
                continue

            entry = (item, res, comp_name, norm_name)
            sent_names_in_run.add((norm_name, comp_name))
            if res.get("region") == "VN":
                vn_results.append(entry)
            else:
                intl_results.append(entry)

        if i + BATCH_SIZE < len(candidates):
            time.sleep(2)

    # Quy tắc: Có cuộc thi VN thì CHỈ gửi VN; không có VN thì mới gửi tối đa 2 cuộc thi quốc tế
    final_list = vn_results if vn_results else intl_results[:2]

    new_count = 0
    for item, res, comp_name, norm_name in final_list:
        official_url = item["url"]
        post_url = None

        # Nếu là bài đăng MXH (LinkedIn, Facebook, Instagram...), tự truy tìm link gốc
        if is_social_url(item["url"]):
            post_url = item["url"]
            found_url = find_official_url(comp_name, res.get("region", "INTL"))
            if found_url:
                print(f"[Found Official] {comp_name} -> {found_url}")
                official_url = found_url

        # Đọc sâu trang gốc (nếu không phải MXH) để kiểm tra hạn thật + lấy thông tin đầy đủ
        if not is_social_url(official_url):
            info = enrich_from_official_url(official_url, comp_name, today_str)
            if info.get("is_match") is False:
                if post_url:
                    official_url = post_url
                    post_url = None
            else:
                if info.get("is_open") is False:
                    print(f"[Skip thực tế đã đóng] {comp_name} ({info.get('deadline')})")
                    mark_seen(conn, f"name://{norm_name}", f"NAME::{comp_name}")
                    continue
                d_iso = info.get("deadline_iso")
                if d_iso and isinstance(d_iso, str) and len(d_iso) == 10 and d_iso < today_str:
                    print(f"[Skip hết hạn từ web gốc] {comp_name} ({d_iso})")
                    mark_seen(conn, f"name://{norm_name}", f"NAME::{comp_name}")
                    continue
                if info.get("deadline") and info["deadline"] != "Chưa rõ":
                    res["deadline"] = info["deadline"]
                if info.get("summary"):
                    res["summary"] = info["summary"]

        flag = "🇻🇳" if res.get("region") == "VN" else "🌍"
        if post_url and official_url != post_url:
            links_block = (
                f"🔗 <a href=\"{official_url}\">Trang chính thức & đăng ký</a>\n"
                f"📌 <a href=\"{post_url}\">Bài đăng gốc ({item['source']})</a>"
            )
        else:
            links_block = f"🔗 <a href=\"{official_url}\">Xem chi tiết & đăng ký</a>"

        msg = (
            f"{flag} <b>{comp_name}</b>\n"
            f"🏷 <b>Loại:</b> {res.get('type', item['source'])}\n"
            f"⏰ <b>Hạn đăng ký:</b> {res.get('deadline', 'Chưa rõ')}\n"
            f"📝 <b>Tóm tắt:</b> {res.get('summary', '')}\n"
            f"🔎 <i>Nguồn: {item['source']}</i>\n"
            f"{links_block}"
        )
        send_telegram_message(msg)
        mark_seen(conn, f"name://{norm_name}", f"NAME::{comp_name}")
        new_count += 1

    print(
        f"Hoàn tất! (VN: {len(vn_results)} | Quốc tế: {len(intl_results)}) "
        f"-> Đã gửi {new_count} cuộc thi."
    )
    conn.close()


if __name__ == "__main__":
    main()
