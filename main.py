import base64, hashlib, hmac, io, json, os, time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).parent
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
MAX_ROWS = 20000
SECRET = os.environ.get("FS_SECRET", "change-this-before-deploying")

model = joblib.load(BASE / "best_model.pkl")
scaler = joblib.load(BASE / "scaler.pkl")
demo = pd.read_csv(BASE / "demo_transactions.csv")
app = FastAPI(title="FraudShield")


# ---------- auth (standard library only) ----------
def _hash(p): return hashlib.pbkdf2_hmac("sha256", p.encode(), b"fraudshield", 100_000).hex()
USERS = {"analyst": {"pw": _hash("analyst123"), "role": "analyst"},
         "admin": {"pw": _hash("admin123"), "role": "admin"}}

def _sign(d):
    body = base64.urlsafe_b64encode(json.dumps(d).encode()).decode()
    return body + "." + hmac.new(SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()

def _read(tok):
    try:
        body, sig = tok.rsplit(".", 1)
        good = hmac.new(SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()
        d = json.loads(base64.urlsafe_b64decode(body))
        return d if hmac.compare_digest(sig, good) and d["exp"] > time.time() else None
    except Exception:
        return None

def current(request: Request, admin=False):
    d = _read(request.cookies.get("fs", ""))
    if not d:
        raise HTTPException(401, "Please sign in.")
    if admin and d["role"] != "admin":
        raise HTTPException(403, "This area is for administrators.")
    return d

@app.post("/api/login")
async def login(request: Request, response: Response):
    b = await request.json()
    u = USERS.get(str(b.get("username", "")).strip().lower())
    if not u or not hmac.compare_digest(u["pw"], _hash(str(b.get("password", "")))):
        raise HTTPException(401, "Wrong username or password.")
    name = str(b["username"]).strip().lower()
    response.set_cookie("fs", _sign({"u": name, "role": u["role"], "exp": time.time() + 8 * 3600}),
                        httponly=True, samesite="lax", max_age=8 * 3600)
    return {"user": name, "role": u["role"]}

@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie("fs")
    return {"ok": True}

@app.get("/api/me")
def me(request: Request):
    d = current(request)
    return {"user": d["u"], "role": d["role"]}


# ---------- scoring ----------
def score(df):
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        more = "..." if len(missing) > 6 else ""
        raise HTTPException(422, f"Missing columns: {', '.join(missing[:6])}{more}. Expected Time, V1 to V28 and Amount.")
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise HTTPException(422, "The feature columns contain empty or non-numeric values.")
    X = X.copy()
    X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])
    return model.predict_proba(X)[:, 1]

_P = None
def probs():
    global _P
    if _P is None:
        _P = score(demo)
    return _P


# ---------- public ----------
@app.get("/api/public/demo")
def public_demo():
    p = probs()
    pick = list(demo[demo.Class == 1].index[:3]) + list(demo[demo.Class == 0].index[:3])
    return [{"id": int(i), "p": float(p[i]), "cls": int(demo.Class[i]), "amount": float(demo.Amount[i])} for i in pick]

@app.get("/api/public/stats")
def public_stats():
    f = BASE / "model_comparison.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f).round(4)
    return df.loc[df["PR-AUC"].idxmax()].to_dict()


# ---------- signed-in ----------
@app.get("/api/samples")
def samples(request: Request):
    current(request)
    p = probs()
    return [{"id": int(i), "p": float(p[i]), "cls": int(r["Class"]), "amount": float(r["Amount"]),
             "time": float(r["Time"]), "f": {c: float(r[c]) for c in FEATURES}} for i, r in demo.iterrows()]

@app.post("/api/batch")
async def batch(request: Request):
    current(request)
    text = (await request.body()).decode("utf-8", errors="replace")
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        raise HTTPException(422, "That file could not be read as a CSV.")
    if len(df) > MAX_ROWS:
        raise HTTPException(422, f"Please upload at most {MAX_ROWS:,} rows at a time.")
    p = score(df)
    has = "Class" in df.columns and df["Class"].isin([0, 1]).all()
    return {"n": len(df), "items": [{"i": int(i), "p": float(p[i]), "amount": float(df["Amount"].iloc[i]),
            "time": float(df["Time"].iloc[i]), "cls": int(df["Class"].iloc[i]) if has else None}
            for i in range(len(df))]}

@app.get("/api/metrics")
def metrics(request: Request):
    current(request, admin=True)
    f = BASE / "model_comparison.csv"
    return pd.read_csv(f).round(4).to_dict("records") if f.exists() else []


# ---------- pages ----------
@app.get("/")
def home():
    return FileResponse(BASE / "static" / "landing.html")

@app.get("/app")
def console(request: Request):
    return FileResponse(BASE / "static" / "index.html") if _read(request.cookies.get("fs", "")) else RedirectResponse("/")

app.mount("/assets", StaticFiles(directory=BASE / "assets", check_dir=False), name="assets")
