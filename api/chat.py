"""
Financial Agent API — Vercel Serverless Function
"""
import json
import os
import time
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

# Config from Vercel environment variables
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
FRED_API_KEY = os.environ.get("FRED_API_KEY", "")
API_BASE_URL = "https://api.deepseek.com/v1"
MODEL = "deepseek-chat"
SEC_EDGAR_USER_AGENT = "FinAgent research@finagent.app"
MAX_ITERATIONS = 8
MAX_TOOL_OUTPUT_CHARS = 3000

def get_system_prompt():
    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")
    return f"""你是一位专业的金融分析师。今天的日期是 {today}。

## 核心工作流程
1. 使用工具获取数据，不要凭记忆回答数值问题
2. 对于关键数值，尝试用至少两个不同的信息源进行交叉验证
3. 如果两个来源不一致，以官方来源（SEC filing、FRED）为准
4. 确认数据可靠后，给出最终答案

## 重要规则
- 今天是 {today}，回答时请基于这个日期判断"最近""本周""当前"等时间表述
- 最终回答要简洁明确，直接给出数值答案
- Facebook已更名为Meta，旧ticker FB已改为META
- 美股历史财务数据优先使用SEC EDGAR（最权威）
- 宏观经济数据优先使用FRED
- 最多调用5-6次工具后必须给出答案"""

# ============ Tools ============

def web_search(query, max_results=5):
    """Web search with fallback: ddgs (primary) → duckduckgo_search (legacy)."""
    # Try ddgs (new package, more reliable)
    try:
        from ddgs import DDGS
        results = DDGS().text(query, max_results=max_results)
        if results:
            return json.dumps([{"title": r.get("title",""), "body": r.get("body",""), "href": r.get("href","")} for r in results], ensure_ascii=False)
    except ImportError:
        pass
    except Exception:
        pass

    # Fallback: duckduckgo_search (old package)
    try:
        from duckduckgo_search import DDGS as DDGS_Old
        with DDGS_Old() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if results:
            return json.dumps([{"title": r.get("title",""), "body": r.get("body",""), "href": r.get("href","")} for r in results], ensure_ascii=False)
    except Exception:
        pass

    return json.dumps({"message": "No results found. Try rephrasing your query."})

def yf_get_stock_price(ticker, date):
    try:
        import yfinance as yf
        from datetime import datetime, timedelta
        target = datetime.strptime(date, "%Y-%m-%d")
        hist = yf.Ticker(ticker).history(start=(target-timedelta(days=5)).strftime("%Y-%m-%d"), end=(target+timedelta(days=5)).strftime("%Y-%m-%d"), auto_adjust=False)
        if hist.empty: return json.dumps({"error": f"No data for {ticker}"})
        hist.index = hist.index.tz_localize(None)
        idx = hist.index[hist.index <= target]
        if idx.empty: idx = hist.index
        row = hist.loc[idx[-1]]
        return json.dumps({"ticker": ticker, "date": str(idx[-1].date()), "open": round(float(row["Open"]),2), "close": round(float(row["Close"]),2), "high": round(float(row["High"]),2), "low": round(float(row["Low"]),2)})
    except Exception as e:
        return json.dumps({"error": str(e)})

def yf_get_financials(ticker, statement="income", period="annual"):
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        df = {"income": stock.financials if period=="annual" else stock.quarterly_financials, "balance": stock.balance_sheet if period=="annual" else stock.quarterly_balance_sheet, "cashflow": stock.cashflow if period=="annual" else stock.quarterly_cashflow}.get(statement)
        if df is None or df.empty: return json.dumps({"error": f"No data"})
        result = {}
        for col in df.columns[:4]:
            pk = str(col.date()) if hasattr(col,"date") else str(col)
            result[pk] = {str(k): float(v) for k,v in df[col].items() if v is not None and str(v)!="nan"}
        return json.dumps({"ticker": ticker, "data": result}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})

def yf_get_history(ticker, start, end):
    try:
        import yfinance as yf
        hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
        if hist.empty: return json.dumps({"error": "No data"})
        records = [{"date": str(idx.date()), "open": round(float(row["Open"]),2), "close": round(float(row["Close"]),2)} for idx,row in hist.iterrows()]
        if len(records) > 60:
            records = records[:30] + [{"...": f"{len(records)-60} omitted"}] + records[-30:]
        return json.dumps({"ticker": ticker, "data": records})
    except Exception as e:
        return json.dumps({"error": str(e)})

_CIK_CACHE = {}
def sec_edgar_xbrl_query(ticker, concept, start_year=2010, end_year=2025):
    try:
        import requests
        if ticker.upper() not in _CIK_CACHE:
            r = requests.get("https://www.sec.gov/files/company_tickers.json", headers={"User-Agent": SEC_EDGAR_USER_AGENT}, timeout=10)
            for entry in r.json().values():
                _CIK_CACHE[entry.get("ticker","").upper()] = str(entry.get("cik_str",""))
        cik = _CIK_CACHE.get(ticker.upper(), "")
        if not cik: return json.dumps({"error": f"CIK not found for {ticker}"})
        r = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json", headers={"User-Agent": SEC_EDGAR_USER_AGENT}, timeout=15)
        if r.status_code != 200: return json.dumps({"error": f"SEC returned {r.status_code}"})
        facts = r.json().get("facts", {})
        found = None
        for ns in ["us-gaap","ifrs-full","dei"]:
            if concept in facts.get(ns,{}): found = facts[ns][concept]; break
            for k in facts.get(ns,{}):
                if k.lower() == concept.lower(): found = facts[ns][k]; concept=k; break
            if found: break
        if not found: return json.dumps({"error": f"Concept '{concept}' not found", "available": list(facts.get("us-gaap",{}).keys())[:20]})
        entries = found.get("units",{}).get("USD",[]) or found.get("units",{}).get("USD/shares",[]) or found.get("units",{}).get("shares",[])
        results, seen = [], set()
        for e in entries:
            ed = e.get("end",""); y = int(ed[:4]) if len(ed)>=4 else 0
            if start_year<=y<=end_year and e.get("form","") in ("10-K","10-Q"):
                key = f"{ed}_{e.get('form')}"
                if key not in seen: seen.add(key); results.append({"end_date":ed,"value":e.get("val"),"form":e.get("form"),"fy":e.get("fy"),"fp":e.get("fp")})
        results.sort(key=lambda x:x["end_date"])
        return json.dumps({"ticker":ticker,"concept":concept,"source":"SEC EDGAR","results":results[-12:]})
    except Exception as e:
        return json.dumps({"error": str(e)})

def fred_get_series(series_id, start_date="2010-01-01", end_date="2025-12-31"):
    try:
        import requests
        if not FRED_API_KEY: return json.dumps({"error": "FRED key not set"})
        r = requests.get("https://api.stlouisfed.org/fred/series/observations", params={"series_id":series_id,"api_key":FRED_API_KEY,"file_type":"json","observation_start":start_date,"observation_end":end_date}, timeout=15)
        if r.status_code != 200: return json.dumps({"error": f"FRED returned {r.status_code}"})
        obs = r.json().get("observations",[])
        return json.dumps({"series_id":series_id,"source":"FRED","data":[{"date":o["date"],"value":float(o["value"]) if o["value"]!="." else None} for o in obs[-20:]]})
    except Exception as e:
        return json.dumps({"error": str(e)})

TOOL_SCHEMAS = [
    {"type":"function","function":{"name":"web_search","description":"Search the web.","parameters":{"type":"object","properties":{"query":{"type":"string"},"max_results":{"type":"integer","default":5}},"required":["query"]}}},
    {"type":"function","function":{"name":"yf_get_stock_price","description":"Get stock price for a date.","parameters":{"type":"object","properties":{"ticker":{"type":"string"},"date":{"type":"string"}},"required":["ticker","date"]}}},
    {"type":"function","function":{"name":"yf_get_financials","description":"Get financial statements.","parameters":{"type":"object","properties":{"ticker":{"type":"string"},"statement":{"type":"string","enum":["income","balance","cashflow"]},"period":{"type":"string","enum":["annual","quarterly"]}},"required":["ticker","statement"]}}},
    {"type":"function","function":{"name":"yf_get_history","description":"Get historical OHLCV data.","parameters":{"type":"object","properties":{"ticker":{"type":"string"},"start":{"type":"string"},"end":{"type":"string"}},"required":["ticker","start","end"]}}},
    {"type":"function","function":{"name":"sec_edgar_xbrl_query","description":"Query SEC EDGAR XBRL for official US company financials (all years). Concepts: Revenues, NetIncomeLoss, StockholdersEquity, Assets, OperatingIncomeLoss, RetainedEarningsAccumulatedDeficit, Goodwill, LiabilitiesCurrent, etc.","parameters":{"type":"object","properties":{"ticker":{"type":"string"},"concept":{"type":"string"},"start_year":{"type":"integer","default":2010},"end_year":{"type":"integer","default":2025}},"required":["ticker","concept"]}}},
    {"type":"function","function":{"name":"fred_get_series","description":"Get FRED economic data. Series: GDP, FEDFUNDS, UNRATE, CPIAUCSL, DGS10, M2V, A191RL1Q225SBEA","parameters":{"type":"object","properties":{"series_id":{"type":"string"},"start_date":{"type":"string"},"end_date":{"type":"string"}},"required":["series_id"]}}},
]

DISPATCH = {
    "web_search": lambda a: web_search(a["query"], a.get("max_results",5)),
    "yf_get_stock_price": lambda a: yf_get_stock_price(a["ticker"], a["date"]),
    "yf_get_financials": lambda a: yf_get_financials(a["ticker"], a["statement"], a.get("period","annual")),
    "yf_get_history": lambda a: yf_get_history(a["ticker"], a["start"], a["end"]),
    "sec_edgar_xbrl_query": lambda a: sec_edgar_xbrl_query(a["ticker"], a["concept"], a.get("start_year",2010), a.get("end_year",2025)),
    "fred_get_series": lambda a: fred_get_series(a["series_id"], a.get("start_date","2010-01-01"), a.get("end_date","2025-12-31")),
}

# ============ Agent Loop ============

def run_agent(question):
    from openai import OpenAI
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    messages = [{"role":"system","content":get_system_prompt()},{"role":"user","content":question}]
    trajectory = []

    for i in range(MAX_ITERATIONS):
        try:
            resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOL_SCHEMAS, tool_choice="auto", temperature=0.1, max_tokens=4096)
            msg = resp.choices[0].message
            reasoning = getattr(msg, 'reasoning_content', None)
            if msg.tool_calls:
                am = {"role":"assistant","content":msg.content or "","tool_calls":[{"id":tc.id,"type":"function","function":{"name":tc.function.name,"arguments":tc.function.arguments}} for tc in msg.tool_calls]}
                if reasoning: am["reasoning_content"] = reasoning
                messages.append(am)
                for tc in msg.tool_calls:
                    name = tc.function.name
                    try: args = json.loads(tc.function.arguments)
                    except: args = {}
                    result = DISPATCH.get(name, lambda a: json.dumps({"error":"unknown"}))(args)
                    if len(result) > MAX_TOOL_OUTPUT_CHARS: result = result[:MAX_TOOL_OUTPUT_CHARS]+"...[truncated]"
                    trajectory.append({"step":i+1,"tool":name,"args":args,"result":result[:300]})
                    messages.append({"role":"tool","tool_call_id":tc.id,"content":result})
            else:
                return {"answer": msg.content or "", "trajectory": trajectory}
        except Exception as e:
            if "429" in str(e): time.sleep(3); continue
            trajectory.append({"step":i+1,"tool":"ERROR","args":{},"result":str(e)[:200]})
            break

    # Force answer
    try:
        messages.append({"role":"user","content":"Give your final answer NOW based on data gathered. Be concise."})
        resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0.1, max_tokens=2048)
        ans = resp.choices[0].message.content or ""
        if "<tool_call>" in ans: ans = ans.split("<tool_call>")[0].strip() or "Unable to determine."
        return {"answer": ans, "trajectory": trajectory}
    except:
        return {"answer": "Error generating answer.", "trajectory": trajectory}

# ============ API Endpoint ============

@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    question = body.get("question", "")
    if not question:
        return JSONResponse({"error": "No question provided"}, status_code=400)
    if not API_KEY:
        return JSONResponse({"error": "DEEPSEEK_API_KEY not configured"}, status_code=500)
    result = run_agent(question)
    return JSONResponse(result)

@app.get("/api/chat")
async def chat_health():
    return JSONResponse({"status": "ok", "model": MODEL, "tools": len(TOOL_SCHEMAS)})
