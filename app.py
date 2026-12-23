"""AI chatbot for eCommerce. Run: python app.py"""
import re
import sqlite3
from difflib import get_close_matches
from datetime import date, datetime, timedelta

from flask import Flask, g, jsonify, redirect, request, send_file
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

app = Flask(__name__)
DB, ADMIN_PASSWORD = "shop.db", "admin123"  # change the password before any real use
stemmer = PorterStemmer()

PRODUCTS = [
    (1, "Wireless Earbuds", 59, "electronics", "audio headphones music earphones"),
    (2, "Smart Watch", 129, "electronics", "fitness wearable gym"),
    (3, "Power Bank", 35, "electronics", "charger battery phone"),
    (4, "Cotton Hoodie", 48, "apparel", "sweatshirt clothes winter"),
    (5, "Running Shoes", 89, "apparel", "sneakers footwear sports"),
    (6, "Classic Tee", 19, "apparel", "shirt tshirt clothes"),
    (7, "Laptop Backpack", 65, "accessories", "bag travel"),
    (8, "Steel Bottle", 24, "accessories", "water flask gym"),
    (9, "Bluetooth Speaker", 45, "electronics", "audio music portable"),
    (10, "Wireless Mouse", 18, "electronics", "computer laptop"),
    (11, "Mechanical Keyboard", 72, "electronics", "computer typing gaming"),
    (12, "Desk Lamp", 28, "electronics", "light study"),
    (13, "Charging Cable", 9, "electronics", "usb charger phone"),
    (14, "Denim Jacket", 75, "apparel", "clothes winter"),
    (15, "Jogger Pants", 34, "apparel", "trousers clothes gym"),
    (16, "Baseball Cap", 15, "apparel", "hat summer"),
    (17, "Wool Scarf", 22, "apparel", "muffler winter"),
    (18, "Cotton Socks", 8, "apparel", "footwear clothes"),
    (19, "Leather Wallet", 30, "accessories", "purse money"),
    (20, "Phone Case", 12, "accessories", "mobile cover"),
    (21, "Yoga Mat", 26, "accessories", "fitness gym exercise"),
    (22, "Travel Umbrella", 16, "accessories", "rain monsoon"),
    (23, "Coffee Mug", 11, "accessories", "cup tea"),
    (24, "Notebook Set", 10, "accessories", "diary stationery study"),
    (25, "Electric Kettle", 32, "home", "kitchen appliance"),
    (26, "Frying Pan", 27, "home", "kitchen cooking"),
    (27, "Table Clock", 17, "home", "decor time"),
    (28, "Cushion Set", 23, "home", "decor sofa"),
    (29, "Scented Candle", 13, "home", "decor fragrance"),
    (30, "Bed Sheet", 36, "home", "bedroom linen"),
    (31, "Cricket Bat", 40, "sports", "outdoor game"),
    (32, "Football", 21, "sports", "outdoor soccer"),
    (33, "Badminton Racket", 25, "sports", "outdoor shuttle"),
    (34, "Dumbbell Set", 55, "sports", "weights gym"),
    (35, "Skipping Rope", 7, "sports", "exercise gym"),
    (36, "HD Webcam", 39, "electronics", "camera computer"),
    (37, "Gaming Headset", 55, "electronics", "audio gaming"),
    (38, "Formal Shirt", 33, "apparel", "office clothes"),
    (39, "Canvas Sneakers", 44, "apparel", "footwear casual"),
    (40, "Sling Bag", 29, "accessories", "travel purse"),
]
FAQS = [
    ("return refund exchange", "Return unused items within 30 days for a full refund."),
    ("size sizing", "Apparel comes in S to XL. If you are between sizes, choose the larger one."),
    ("shipping delivery", "Delivery takes 3-5 business days. Free over $50."),
    ("payment pay upi card", "We accept UPI, debit and credit cards."),
]
ORDERS = [("1024", "Out for delivery", 0), ("1025", "In transit", 3), ("1026", "Packed", 5)]

# Intent classification: training phrases per intent
TRAINING = {
    "greeting": "hi|hello|hey there|good morning|good evening",
    "thanks": "thanks|thank you|great thanks|bye|goodbye",
    "search": "show me products|i want to buy|do you have|looking for|search items|show catalog",
    "recommend": "recommend something|suggest a gift|what should i buy|best products|any suggestions for me",
    "order_status": "where is my order|track my order|order status|has my package shipped|when will it arrive",
    "complaint": "this is terrible|my item is broken|i want to complain|wrong product received|very bad service",
    "human": "talk to a human|connect me to an agent|customer care|speak to a person|i need support staff",
}
X = [phrase for v in TRAINING.values() for phrase in v.split("|")]
y = [name for name, v in TRAINING.items() for _ in v.split("|")]
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=10, max_iter=1000)).fit(X, y)

NEGATIVE = {stemmer.stem(w) for w in
            "angry bad terrible worst broken damaged late delayed wrong useless hate frustrated urgent disappointed cheated".split()}
carts, last = {}, {}  # per session: cart items, last search results
history = {}  # session id -> categories the shopper viewed or bought


def stems(text):
    return {stemmer.stem(t) for t in wordpunct_tokenize(text.lower()) if t.isalnum()}


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB)
    return g.db


@app.teardown_appcontext
def close_db(_):
    if "db" in g:
        g.db.close()


def setup():
    with sqlite3.connect(DB) as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY, name TEXT, price INT, category TEXT, tags TEXT);
        CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY, status TEXT, days INT);
        CREATE TABLE IF NOT EXISTS faqs(keywords TEXT UNIQUE, answer TEXT);
        CREATE TABLE IF NOT EXISTS logs(time TEXT, message TEXT, intent TEXT, confidence REAL,
                                        sentiment TEXT, escalated INT);""")
        con.executemany("INSERT OR IGNORE INTO products VALUES(?,?,?,?,?)", PRODUCTS)
        con.executemany("INSERT OR IGNORE INTO orders VALUES(?,?,?)", ORDERS)
        con.executemany("INSERT OR IGNORE INTO faqs VALUES(?,?)", FAQS)


def as_products(rows):
    return [{"id": r[0], "name": r[1], "price": r[2]} for r in rows]


def correct(text, rows):
    """Fix small spelling mistakes using words the bot already knows."""
    faq_words = " ".join(k for (k,) in db().execute("SELECT keywords FROM faqs"))
    known = set(wordpunct_tokenize(" ".join(
        [r[1] + " " + r[3] + " " + r[4] for r in rows] + X + [faq_words,
         "cart view check show cheap cheaper cheapest expensive under below over above track order return"]).lower()))

    def fix(match):
        word = match.group()
        close = [] if word in known else get_close_matches(word, known, n=1, cutoff=0.8)
        return close[0] if close else word

    return re.sub(r"[a-z]{4,}", fix, text.lower())


def respond(original, sid):
    rows = db().execute("SELECT * FROM products").fetchall()
    text = correct(original, rows)
    words = stems(text)
    probs = model.predict_proba([text])[0]
    confidence = float(probs.max())
    intent = model.classes_[probs.argmax()]
    negative = bool(words & NEGATIVE)

    # Entity recognition: order ID, price limits, category, product words
    order = re.search(r"(?:order|track)\D{0,12}?(\d{3,})|#(\d{3,})", text)
    under = re.search(r"(?:under|below|less than)\s*\$?(\d+)", text)
    over = re.search(r"(?:over|above|more than)\s*\$?(\d+)", text)
    category = next((r[3] for r in rows if stemmer.stem(r[3]) in words), None)
    scores = {r[0]: len(words & stems(r[1] + " " + r[4])) for r in rows}
    top = max(scores.values(), default=0)
    named = [r for r in rows if top and scores[r[0]] == top]  # best matches only
    if category:
        named = [r for r in named if r[3] == category]
    price_sort = re.search(r"cheap|budget|low price|expensive|costl", text)
    show_all = re.search(r"all products|show products|show catalog", text)
    faq = next((a for k, a in db().execute("SELECT keywords, answer FROM faqs") if words & stems(k)), None)

    reply, products, escalate = "", [], False
    if order:
        intent, confidence = "order_status", 1.0
        number = order.group(1) or order.group(2)
        row = db().execute("SELECT status, days FROM orders WHERE id=?", (number,)).fetchone()
        if row:
            eta = (date.today() + timedelta(days=row[1])).strftime("%d %b")
            reply = f"Order #{number}: {row[0]}. Expected {eta}."
        else:
            reply = f"I couldn't find order #{number}. Please check the number."
    elif re.search(r"\b(view|show|my|check)\b.*\bcart\b|^cart$", text):
        intent, confidence = "cart", 1.0
        items = [r for i in carts.get(sid, []) for r in rows if r[0] == i]
        reply = (f"Your cart has {len(items)} item(s): {', '.join(r[1] for r in items)}. "
                 f"Total ${sum(r[2] for r in items)}.") if items else "Your cart is empty."
    elif intent == "human":
        escalate = True
    elif faq:
        intent, confidence, reply = "faq", 1.0, faq
    elif (named or category or under or over or price_sort or show_all) and intent != "complaint":
        intent, confidence = "search", 1.0
        pool = named or rows
        if price_sort and not (named or category or show_all):
            pool = [r for r in rows if r[0] in last.get(sid, [])] or rows  # follow-up question
        found = [r for r in pool if (not category or r[3] == category)
                 and (not under or r[2] <= int(under.group(1)))
                 and (not over or r[2] >= int(over.group(1)))]
        if found:
            last[sid] = [r[0] for r in found]
            history.setdefault(sid, []).append(found[0][3])
        if price_sort:
            found = sorted(found, key=lambda r: r[2], reverse=bool(re.search("expensive|costl", text)))[:3]
        reply = "Here is what I found:" if found else "Nothing matches that. Try another budget."
        if len(found) > 6:
            reply = f"Showing 6 of {len(found)} items. Add a category or budget to narrow them:"
        products = as_products(found[:6])
    elif confidence < 0.25 or (intent in ("greeting", "thanks") and not re.search(
            r"\b(hi|hello|hey|good (morning|evening)|thanks?|bye|goodbye)\b", text)):
        intent, escalate = "unknown", True
        reply = "I'm not sure I understood."
    elif intent in ("search", "recommend"):
        seen = history.get(sid)
        picks = [r for r in rows if not seen or r[3] == seen[-1]][:3]
        products = as_products(picks)
        reply = "Based on what you viewed:" if seen else "Popular picks for you:"
    else:
        reply = {"greeting": "Hello! How can I help you shop today?",
                 "thanks": "You're welcome. Happy shopping!",
                 "order_status": "Please send your order number, like: track order 1024.",
                 "complaint": "I'm sorry about that."}[intent]

    if negative or intent == "complaint":
        escalate = True
    if escalate:
        reply += " I've flagged this chat for a support agent."

    db().execute("INSERT INTO logs VALUES(?,?,?,?,?,?)",
                 (datetime.now().strftime("%d %b %H:%M"), original, intent, round(confidence, 2),
                  "negative" if negative else "neutral", int(escalate)))
    db().commit()
    return {"reply": reply.strip(), "products": products, "intent": intent}


@app.get("/")
def home():
    return send_file("chat.html")


@app.get("/api/products")
def product_list():
    rows = db().execute("SELECT * FROM products").fetchall()
    return jsonify([dict(zip(("id", "name", "price", "category", "tags"), r)) for r in rows])


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    text = str(data.get("message", "")).strip()[:500]
    if not text:
        return jsonify(error="Empty message"), 400
    return jsonify(respond(text, str(data.get("session", ""))))


@app.post("/api/cart")
def cart():
    data = request.get_json(silent=True) or {}
    row = db().execute("SELECT category FROM products WHERE id=?", (data.get("id"),)).fetchone()
    if row:
        sid = str(data.get("session", ""))
        history.setdefault(sid, []).append(row[0])
        carts.setdefault(sid, []).append(data.get("id"))
    return jsonify(ok=bool(row))


@app.route("/admin", methods=["GET", "POST"])
def admin():
    auth = request.authorization
    if not auth or auth.password != ADMIN_PASSWORD:
        return "Login required", 401, {"WWW-Authenticate": "Basic realm=Admin"}
    if request.method == "POST":
        k, a = request.form.get("keywords", "").strip(), request.form.get("answer", "").strip()
        if k and a:
            db().execute("INSERT OR REPLACE INTO faqs VALUES(?,?)", (k, a))
            db().commit()
        return redirect("/admin")
    from flask import render_template_string
    logs = db().execute("SELECT * FROM logs ORDER BY rowid DESC LIMIT 100").fetchall()
    return render_template_string(ADMIN_PAGE, logs=logs)


ADMIN_PAGE = """<!doctype html><title>Admin</title>
<style>body{font-family:sans-serif;margin:2rem}td,th{border:1px solid #ccc;padding:6px}table{border-collapse:collapse}.x{background:#fde8e4}</style>
<h1>Admin dashboard</h1><h2>Add or update FAQ</h2>
<form method="post"><input name="keywords" placeholder="Keywords" required>
<input name="answer" placeholder="Answer" size="50" required> <button>Save FAQ</button></form>
<h2>Chat logs</h2><p>Highlighted rows need a support agent.</p>
<table><tr><th>Time<th>Message<th>Intent<th>Confidence<th>Sentiment</tr>
{% for r in logs %}<tr class="{{ 'x' if r[5] }}">{% for v in r[:5] %}<td>{{ v }}</td>{% endfor %}</tr>{% endfor %}</table>"""

setup()
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
