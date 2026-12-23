"""AI chatbot for eCommerce. Run: python app.py"""
import re
import sqlite3
from datetime import date, datetime, timedelta

from flask import Flask, g, jsonify, redirect, request, send_file
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

app = Flask(__name__)
DB, ADMIN_PASSWORD = "shop.db", "admin787"  # change the password before any real use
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


def respond(text, sid):
    words = stems(text)
    probs = model.predict_proba([text.lower()])[0]
    confidence = float(probs.max())
    intent = model.classes_[probs.argmax()]
    negative = bool(words & NEGATIVE)

    # Entity recognition: order ID, price limit, category, product words
    order = re.search(r"(?:order|track)\D{0,12}?(\d{3,})|#(\d{3,})", text.lower())
    limit = re.search(r"(?:under|below|less than)\s*\$?(\d+)", text.lower())
    rows = db().execute("SELECT * FROM products").fetchall()
    category = next((r[3] for r in rows if stemmer.stem(r[3]) in words), None)
    named = [r for r in rows if words & stems(r[1] + " " + r[4])]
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
    elif intent == "human":
        escalate = True
    elif faq:
        intent, confidence, reply = "faq", 1.0, faq
    elif (named or category or limit) and intent != "complaint":
        intent, confidence = "search", 1.0
        found = named or rows
        found = [r for r in found if (not category or r[3] == category)
                 and (not limit or r[2] <= int(limit.group(1)))]
        products = as_products(found)
        reply = "Here is what I found:" if found else "Nothing matches that. Try another budget."
        if found:
            history.setdefault(sid, []).append(found[0][3])
    elif confidence < 0.25:
        intent, escalate = "unknown", True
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
                 (datetime.now().strftime("%d %b %H:%M"), text, intent, round(confidence, 2),
                  "negative" if negative else "neutral", int(escalate)))
    db().commit()
    return {"reply": reply.strip(), "products": products, "intent": intent}


@app.get("/")
def home():
    return send_file("chat.html")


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
        history.setdefault(str(data.get("session", "")), []).append(row[0])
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