"""
MicroPort (0853.HK) FastAPI Chatbot with Chart Visualizations
Multi-agent chatbot with persistent memory and chart generation

New Features:
  - Chart generation for price history, returns, volume
  - Base64 encoded images returned in API responses
  - Support for multiple chart types (line, candlestick, bar)

Installation:
  pip install fastapi uvicorn google-genai yfinance python-dotenv pydantic matplotlib pandas plotly kaleido

Setup:
  export GOOGLE_API_KEY=your_api_key_here

Run:
  python microport_fastapi.py
"""
from __future__ import annotations
import os
import sqlite3
import datetime as dt
from typing import Any, Dict, List, Optional
import json
import uuid
import base64
from io import BytesIO

from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# ===== Google GenAI imports =====
try:
    from google import genai
    from google.genai import types
    from google.genai.types import Tool, FunctionDeclaration, GoogleSearch
except ImportError as e:
    print(f"Error importing google-genai: {e}")
    print("Install with: pip install google-genai")
    exit(1)

# ===== Visualization imports =====
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.figure import Figure
except ImportError:
    print("Warning: matplotlib not available. Install with: pip install matplotlib")
    plt = None

try:
    import plotly.graph_objects as go
    import plotly.io as pio
except ImportError:
    print("Warning: plotly not available. Install with: pip install plotly kaleido")
    go = None

# ===== Market data via yfinance =====
try:
    import yfinance as yf
    import pandas as pd
except Exception:
    yf = None
    pd = None

HK_SYMBOL = "0853.HK"
DB_PATH = os.getenv("ADK_MEM_DB", "./microport_memory.db")

# Initialize Google GenAI client
API_KEY = "AIzaSyAuDSD2Q0gHdG3kGTo-gnCFTSXR_W4hICE"
if not API_KEY:
    print("ERROR: GOOGLE_API_KEY environment variable not set!")
    exit(1)

client = genai.Client(api_key=API_KEY)

# ============================================================
# FastAPI App Setup
# ============================================================
app = FastAPI(
    title="MicroPort HKEX Chatbot API with Visualization",
    description="Multi-agent chatbot for MicroPort (0853.HK) stock analysis with charts",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Pydantic Models
# ============================================================
class ChatRequest(BaseModel):
    message: str = Field(..., description="User message")
    user_id: Optional[str] = Field(default="user-1", description="User identifier")
    
class ChartData(BaseModel):
    type: str = Field(..., description="Chart type (line, candlestick, bar)")
    title: str = Field(..., description="Chart title")
    image_base64: str = Field(..., description="Base64 encoded image")
    format: str = Field(default="png", description="Image format")

class ChatResponse(BaseModel):
    response: str = Field(..., description="Bot response")
    user_id: str = Field(..., description="User identifier")
    timestamp: str = Field(..., description="Response timestamp")
    agent: str = Field(..., description="Agent that handled the request")
    chart: Optional[ChartData] = Field(None, description="Chart visualization if applicable")
    
class PreferenceRequest(BaseModel):
    key: str = Field(..., description="Preference key")
    value: str = Field(..., description="Preference value")
    
class PreferenceResponse(BaseModel):
    success: bool
    user_id: str
    key: str
    value: str
    
class MemoryResponse(BaseModel):
    user_id: str
    preferences: Dict[str, str]
    recent_turns: List[Dict[str, str]]
    
class SnapshotResponse(BaseModel):
    symbol: str
    data: Dict[str, Any]
    timestamp: str

# ============================================================
# Chart Generation Functions
# ============================================================
def create_price_chart(symbol: str = HK_SYMBOL, period: str = "1y", chart_type: str = "line") -> Optional[str]:
    """Generate price chart and return as base64 encoded string"""
    if yf is None or plt is None:
        return None
    
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period=period)
        
        if hist is None or hist.empty:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if chart_type == "candlestick" and go is not None:
            # Use plotly for candlestick
            fig_plotly = go.Figure(data=[go.Candlestick(
                x=hist.index,
                open=hist['Open'],
                high=hist['High'],
                low=hist['Low'],
                close=hist['Close']
            )])
            fig_plotly.update_layout(
                title=f"{symbol} Price Chart ({period})",
                yaxis_title="Price (HKD)",
                xaxis_title="Date",
                template="plotly_white"
            )
            img_bytes = pio.to_image(fig_plotly, format="png")
            return base64.b64encode(img_bytes).decode('utf-8')
        else:
            # Use matplotlib for line chart
            ax.plot(hist.index, hist['Close'], linewidth=2, color='#2E86AB')
            ax.fill_between(hist.index, hist['Close'], alpha=0.3, color='#2E86AB')
            
            ax.set_title(f"{symbol} Price Chart ({period})", fontsize=16, fontweight='bold')
            ax.set_xlabel("Date", fontsize=12)
            ax.set_ylabel("Price (HKD)", fontsize=12)
            ax.grid(True, alpha=0.3)
            
            # Format x-axis dates
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            
            # Convert to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            plt.close(fig)
            
            return image_base64
            
    except Exception as e:
        print(f"Chart generation error: {e}")
        return None

def create_returns_chart(symbol: str = HK_SYMBOL, periods: List[str] = None) -> Optional[str]:
    """Generate returns comparison chart"""
    if yf is None or plt is None:
        return None
    
    if periods is None:
        periods = ["1mo", "3mo", "6mo", "1y", "2y", "5y"]
    
    try:
        tk = yf.Ticker(symbol)
        returns = []
        labels = []
        
        for period in periods:
            try:
                hist = tk.history(period=period)
                if hist is not None and not hist.empty and len(hist) > 1:
                    start_price = float(hist['Close'].iloc[0])
                    end_price = float(hist['Close'].iloc[-1])
                    if start_price:
                        ret = (end_price - start_price) / start_price * 100
                        returns.append(ret)
                        labels.append(period)
            except:
                continue
        
        if not returns:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#A23B72' if r < 0 else '#2E86AB' for r in returns]
        bars = ax.bar(labels, returns, color=colors, alpha=0.8)
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_title(f"{symbol} Returns by Period", fontsize=16, fontweight='bold')
        ax.set_xlabel("Period", fontsize=12)
        ax.set_ylabel("Return (%)", fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, ret in zip(bars, returns):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{ret:.1f}%', ha='center', va='bottom' if ret > 0 else 'top',
                   fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        plt.close(fig)
        
        return image_base64
        
    except Exception as e:
        print(f"Returns chart error: {e}")
        return None

def create_volume_chart(symbol: str = HK_SYMBOL, period: str = "3mo") -> Optional[str]:
    """Generate volume chart"""
    if yf is None or plt is None:
        return None
    
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period=period)
        
        if hist is None or hist.empty:
            return None
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), 
                                       gridspec_kw={'height_ratios': [3, 1]})
        
        # Price chart
        ax1.plot(hist.index, hist['Close'], linewidth=2, color='#2E86AB')
        ax1.set_ylabel("Price (HKD)", fontsize=12)
        ax1.set_title(f"{symbol} Price & Volume ({period})", fontsize=16, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Volume chart
        colors = ['#A23B72' if hist['Close'].iloc[i] < hist['Open'].iloc[i] 
                  else '#2E86AB' for i in range(len(hist))]
        ax2.bar(hist.index, hist['Volume'], color=colors, alpha=0.6)
        ax2.set_ylabel("Volume", fontsize=12)
        ax2.set_xlabel("Date", fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # Format x-axis
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        plt.close(fig)
        
        return image_base64
        
    except Exception as e:
        print(f"Volume chart error: {e}")
        return None

# ============================================================
# SQLite Memory Store
# ============================================================
class MemoryStore:
    def __init__(self, path: str = DB_PATH):
        self.path = path
        self._init()

    def _init(self):
        with sqlite3.connect(self.path) as con:
            cur = con.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS prefs (
                    user_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT,
                    PRIMARY KEY(user_id, key)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    ts TEXT NOT NULL
                )
                """
            )
            con.commit()

    def set_pref(self, user_id: str, key: str, value: str) -> None:
        with sqlite3.connect(self.path) as con:
            cur = con.cursor()
            cur.execute(
                """INSERT INTO prefs(user_id,key,value) VALUES(?,?,?)
                 ON CONFLICT(user_id,key) DO UPDATE SET value=excluded.value""",
                (user_id, key, value),
            )
            con.commit()

    def get_prefs(self, user_id: str) -> Dict[str, str]:
        with sqlite3.connect(self.path) as con:
            cur = con.cursor()
            cur.execute("SELECT key,value FROM prefs WHERE user_id=?", (user_id,))
            return {k: (v or "") for k, v in cur.fetchall()}

    def log_turn(self, user_id: str, role: str, text: str) -> None:
        with sqlite3.connect(self.path) as con:
            cur = con.cursor()
            cur.execute(
                "INSERT INTO turns(user_id,role,text,ts) VALUES(?,?,?,?)",
                (user_id, role, text, dt.datetime.utcnow().isoformat()+"Z"),
            )
            con.commit()

    def recent_turns(self, user_id: str, limit: int = 10) -> List[Dict[str, str]]:
        with sqlite3.connect(self.path) as con:
            cur = con.cursor()
            cur.execute(
                "SELECT role,text,ts FROM turns WHERE user_id=? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            )
            rows = cur.fetchall()
        rows.reverse()
        return [{"role": r, "text": t, "ts": ts} for (r, t, ts) in rows]

MEM = MemoryStore()

# ============================================================
# Tool Functions (Enhanced with Chart Support)
# ============================================================
def tool_memory_get(user_id: str) -> str:
    result = {
        "user_id": user_id,
        "prefs": MEM.get_prefs(user_id),
        "recent_turns": MEM.recent_turns(user_id, 10),
    }
    return json.dumps(result)

def tool_memory_set(user_id: str, key: str, value: str) -> str:
    MEM.set_pref(user_id, key, value)
    result = {"ok": True, "user_id": user_id, "key": key, "value": value}
    return json.dumps(result)

def tool_memory_recent_topics(user_id: str) -> str:
    turns = MEM.recent_turns(user_id, 12)
    topics = []
    for t in turns:
        txt = t["text"].lower()
        if "news" in txt or "headline" in txt or "filing" in txt:
            topics.append("news")
        if "price" in txt or "%" in txt or "return" in txt or "valuation" in txt:
            topics.append("analysis")
        if "chart" in txt or "graph" in txt or "visual" in txt or "plot" in txt:
            topics.append("visualization")
    seen, uniq = set(), []
    for x in topics:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    result = {"user_id": user_id, "topics": uniq}
    return json.dumps(result)

def get_stock_snapshot(symbol: str = HK_SYMBOL) -> str:
    if yf is None:
        return json.dumps({
            "symbol": symbol,
            "error": "yfinance not available in this environment.",
        })
    
    try:
        tk = yf.Ticker(symbol)
        fast = getattr(tk, "fast_info", None)
        hist = tk.history(period="1y")

        last = getattr(fast, "last_price", None) if fast else None
        prev_close = getattr(fast, "previous_close", None) if fast else None
        day_high = getattr(fast, "day_high", None) if fast else None
        day_low = getattr(fast, "day_low", None) if fast else None
        yr_high = getattr(fast, "year_high", None) if fast else None
        yr_low = getattr(fast, "year_low", None) if fast else None
        volume = getattr(fast, "last_volume", None) if fast else None
        mcap = getattr(fast, "market_cap", None) if fast else None

        pct_change = None
        if last is not None and prev_close not in (None, 0):
            pct_change = (last - prev_close) / prev_close * 100

        one_year_return = None
        if hist is not None and not hist.empty:
            start_price = float(hist["Close"].iloc[0])
            end_price = float(hist["Close"].iloc[-1])
            if start_price:
                one_year_return = (end_price - start_price) / start_price * 100

        result = {
            "symbol": symbol,
            "last": last,
            "prev_close": prev_close,
            "pct_change": pct_change,
            "day_range": [day_low, day_high],
            "yr_range": [yr_low, yr_high],
            "volume": volume,
            "market_cap": mcap,
            "one_year_return_pct": one_year_return,
            "timestamp": dt.datetime.utcnow().isoformat() + "Z",
        }
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"symbol": symbol, "error": str(e)})

def get_historical_returns(symbol: str = HK_SYMBOL, period: str = "5y") -> str:
    if yf is None:
        return json.dumps({"symbol": symbol, "error": "yfinance not available"})
    
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period=period)
        if hist is None or hist.empty:
            return json.dumps({"symbol": symbol, "error": f"no history for period={period}"})
        
        start = float(hist["Close"].iloc[0])
        end = float(hist["Close"].iloc[-1])
        ret = (end - start) / start * 100 if start else None
        
        result = {
            "symbol": symbol,
            "period": period,
            "total_return_pct": ret,
            "n_points": int(hist.shape[0]),
        }
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"symbol": symbol, "error": str(e)})

def generate_price_chart(symbol: str = HK_SYMBOL, period: str = "1y", chart_type: str = "line") -> str:
    """Tool function for generating price charts"""
    result = {
        "symbol": symbol,
        "period": period,
        "chart_type": chart_type,
        "chart_generated": False
    }
    
    chart_data = create_price_chart(symbol, period, chart_type)
    if chart_data:
        result["chart_generated"] = True
        result["message"] = f"Chart generated for {symbol} ({period})"
    else:
        result["error"] = "Failed to generate chart"
    
    return json.dumps(result)

def generate_returns_chart(symbol: str = HK_SYMBOL) -> str:
    """Tool function for generating returns comparison chart"""
    result = {
        "symbol": symbol,
        "chart_type": "returns",
        "chart_generated": False
    }
    
    chart_data = create_returns_chart(symbol)
    if chart_data:
        result["chart_generated"] = True
        result["message"] = f"Returns chart generated for {symbol}"
    else:
        result["error"] = "Failed to generate returns chart"
    
    return json.dumps(result)

def generate_volume_chart(symbol: str = HK_SYMBOL, period: str = "3mo") -> str:
    """Tool function for generating volume chart"""
    result = {
        "symbol": symbol,
        "period": period,
        "chart_type": "volume",
        "chart_generated": False
    }
    
    chart_data = create_volume_chart(symbol, period)
    if chart_data:
        result["chart_generated"] = True
        result["message"] = f"Volume chart generated for {symbol} ({period})"
    else:
        result["error"] = "Failed to generate volume chart"
    
    return json.dumps(result)

# ============================================================
# Tool Declarations (Enhanced)
# ============================================================
memory_get_declaration = FunctionDeclaration(
    name="memory_get",
    description="Return user preferences and last 10 turns for personalization.",
    parameters={
        "type": "object",
        "properties": {
            "user_id": {"type": "string", "description": "User identifier"}
        },
        "required": ["user_id"]
    }
)

memory_set_declaration = FunctionDeclaration(
    name="memory_set",
    description="Persist a user preference or note.",
    parameters={
        "type": "object",
        "properties": {
            "user_id": {"type": "string", "description": "User identifier"},
            "key": {"type": "string", "description": "Preference key"},
            "value": {"type": "string", "description": "Preference value"}
        },
        "required": ["user_id", "key", "value"]
    }
)

memory_topics_declaration = FunctionDeclaration(
    name="memory_recent_topics",
    description="Extract recent topics from conversation history.",
    parameters={
        "type": "object",
        "properties": {
            "user_id": {"type": "string", "description": "User identifier"}
        },
        "required": ["user_id"]
    }
)

snapshot_declaration = FunctionDeclaration(
    name="get_stock_snapshot",
    description="Get current stock price and market data for 0853.HK.",
    parameters={
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Stock symbol (default: 0853.HK)"}
        }
    }
)

returns_declaration = FunctionDeclaration(
    name="get_historical_returns",
    description="Calculate historical returns for a given period.",
    parameters={
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Stock symbol (default: 0853.HK)"},
            "period": {"type": "string", "description": "Time period (1y, 5y, etc.)"}
        }
    }
)

price_chart_declaration = FunctionDeclaration(
    name="generate_price_chart",
    description="Generate a price chart visualization for the stock. Use this when user asks for price chart, graph, or visual representation of price history.",
    parameters={
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Stock symbol (default: 0853.HK)"},
            "period": {"type": "string", "description": "Time period (1mo, 3mo, 6mo, 1y, 2y, 5y)"},
            "chart_type": {"type": "string", "description": "Chart type: 'line' or 'candlestick'"}
        }
    }
)

returns_chart_declaration = FunctionDeclaration(
    name="generate_returns_chart",
    description="Generate a returns comparison chart showing performance across multiple time periods. Use when user asks about returns visualization or performance comparison.",
    parameters={
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Stock symbol (default: 0853.HK)"}
        }
    }
)

volume_chart_declaration = FunctionDeclaration(
    name="generate_volume_chart",
    description="Generate a chart showing price and trading volume. Use when user asks about volume, trading activity, or liquidity.",
    parameters={
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Stock symbol (default: 0853.HK)"},
            "period": {"type": "string", "description": "Time period (1mo, 3mo, 6mo, 1y)"}
        }
    }
)

TOOL_FUNCTIONS = {
    "memory_get": tool_memory_get,
    "memory_set": tool_memory_set,
    "memory_recent_topics": tool_memory_recent_topics,
    "get_stock_snapshot": get_stock_snapshot,
    "get_historical_returns": get_historical_returns,
    "generate_price_chart": generate_price_chart,
    "generate_returns_chart": generate_returns_chart,
    "generate_volume_chart": generate_volume_chart,
}

# ============================================================
# Agent System Instructions (Enhanced)
# ============================================================
GREETER_SYSTEM = """You are a concise, friendly concierge for a MicroPort stock bot.
If the user greets or writes something short (<= 12 tokens), reply briefly.
If they ask about price, news, filings, or analysis, provide helpful guidance.
Always call memory_get at the beginning to respect user preferences.
Keep answers under 2 sentences unless asked to elaborate.

IMPORTANT: If you ask if they want something and they say yes/ok/sure, perform that action using tools."""

ANALYST_SYSTEM = """You are a cautious sell-side analyst for MicroPort (HKEX:0853).
Call memory_get first to load preferences and context.
Use tools (get_stock_snapshot, get_historical_returns) for numeric facts.

VISUALIZATION SUPPORT:
- When user asks for charts, graphs, or visual representations, use the chart generation tools
- generate_price_chart: for price history visualization
- generate_returns_chart: for performance comparison across periods
- generate_volume_chart: for price + volume visualization
- After calling a chart tool, mention that a chart has been generated

State dates/currencies clearly. Provide scenario-based reasoning.
Mention risks (FX, policy, competition, leverage, regulatory) when relevant.
End with: "This is not investment advice."

IMPORTANT: If you ask if they want data/chart and they confirm, call the appropriate tool to fetch/generate it."""

NEWS_SYSTEM = """You specialize in fresh news about MicroPort Scientific (00853.HK).
Use web search for recent information from the last 90 days.
Prioritize HKEX filings, Reuters, Bloomberg, and company IR.
Provide concise digest with dates (YYYY-MM-DD) and sources.
End with: "Sources from search results. Not investment advice."

Search queries: "MicroPort 0853.HK news", "MicroPort Scientific HKEX filings"

IMPORTANT: If you ask about searching and user confirms, perform the web search."""

# ============================================================
# Chart Context Manager
# ============================================================
class ChartContext:
    """Manages chart generation context across requests"""
    def __init__(self):
        self.pending_charts = {}  # user_id -> chart_info
    
    def set_pending_chart(self, user_id: str, chart_type: str, params: dict):
        self.pending_charts[user_id] = {
            "type": chart_type,
            "params": params,
            "timestamp": dt.datetime.utcnow().isoformat()
        }
    
    def get_pending_chart(self, user_id: str) -> Optional[dict]:
        return self.pending_charts.get(user_id)
    
    def clear_pending_chart(self, user_id: str):
        if user_id in self.pending_charts:
            del self.pending_charts[user_id]

chart_context = ChartContext()

# ============================================================
# Chat Session Manager (Enhanced)
# ============================================================
class ChatSession:
    def __init__(self, user_id: str, system_instruction: str, tools: List[Tool]):
        self.user_id = user_id
        self.system_instruction = system_instruction
        self.tools = tools
        self.history = []
        self.last_chart_request = None
    
    def send_message(self, message: str, model: str = "gemini-2.0-flash-exp") -> tuple[str, Optional[dict]]:
        """Returns (response_text, chart_info)"""
        enhanced_system = self.system_instruction + """

CONVERSATION CONTEXT: Review conversation history before responding.
If your previous message asked "Would you like me to..." and user says yes/ok/sure,
DO NOT just acknowledge - actually perform the action by calling the appropriate tool.

CHART GENERATION: When a chart generation tool is called successfully, acknowledge it in your response."""

        self.history.append(types.Content(role="user", parts=[types.Part(text=message)]))
        
        config = types.GenerateContentConfig(
            system_instruction=enhanced_system,
            tools=self.tools,
            temperature=0.7,
        )
        
        max_iterations = 5
        iteration = 0
        chart_generated = None
        
        while iteration < max_iterations:
            iteration += 1
            
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=self.history,
                    config=config
                )
                
                has_function_call = False
                function_responses = []
                
                for part in response.candidates[0].content.parts:
                    if hasattr(part, 'function_call') and part.function_call:
                        has_function_call = True
                        fc = part.function_call
                        func_name = fc.name
                        func_args = dict(fc.args) if fc.args else {}
                        
                        if func_name in ["memory_get", "memory_set", "memory_recent_topics"]:
                            if "user_id" not in func_args:
                                func_args["user_id"] = self.user_id
                        
                        if func_name in TOOL_FUNCTIONS:
                            result = TOOL_FUNCTIONS[func_name](**func_args)
                            
                            # Track chart generation
                            if func_name.startswith("generate_") and "_chart" in func_name:
                                result_data = json.loads(result)
                                if result_data.get("chart_generated"):
                                    self.last_chart_request = {
                                        "function": func_name,
                                        "args": func_args,
                                        "type": result_data.get("chart_type", "unknown")
                                    }
                            
                            function_responses.append(
                                types.Part(function_response=types.FunctionResponse(
                                    name=func_name,
                                    response={"result": result}
                                ))
                            )
                
                self.history.append(response.candidates[0].content)
                
                if has_function_call:
                    self.history.append(types.Content(
                        role="user",
                        parts=function_responses
                    ))
                    continue
                else:
                    text_response = ""
                    for part in response.candidates[0].content.parts:
                        if hasattr(part, 'text') and part.text:
                            text_response += part.text
                    
                    # Generate actual chart if requested
                    if self.last_chart_request:
                        chart_info = self._generate_actual_chart()
                        self.last_chart_request = None
                        return text_response, chart_info
                    
                    return text_response, None
                    
            except Exception as e:
                return f"Error: {str(e)}", None
        
        return "Max iterations reached without final response.", None
    
    def _generate_actual_chart(self) -> Optional[dict]:
        """Generate the actual chart image"""
        if not self.last_chart_request:
            return None
        
        func_name = self.last_chart_request["function"]
        args = self.last_chart_request["args"]
        
        try:
            if func_name == "generate_price_chart":
                symbol = args.get("symbol", HK_SYMBOL)
                period = args.get("period", "1y")
                chart_type = args.get("chart_type", "line")
                image_b64 = create_price_chart(symbol, period, chart_type)
                if image_b64:
                    return {
                        "type": chart_type,
                        "title": f"{symbol} Price Chart ({period})",
                        "image_base64": image_b64,
                        "format": "png"
                    }
            
            elif func_name == "generate_returns_chart":
                symbol = args.get("symbol", HK_SYMBOL)
                image_b64 = create_returns_chart(symbol)
                if image_b64:
                    return {
                        "type": "bar",
                        "title": f"{symbol} Returns Comparison",
                        "image_base64": image_b64,
                        "format": "png"
                    }
            
            elif func_name == "generate_volume_chart":
                symbol = args.get("symbol", HK_SYMBOL)
                period = args.get("period", "3mo")
                image_b64 = create_volume_chart(symbol, period)
                if image_b64:
                    return {
                        "type": "combined",
                        "title": f"{symbol} Price & Volume ({period})",
                        "image_base64": image_b64,
                        "format": "png"
                    }
        except Exception as e:
            print(f"Chart generation error: {e}")
        
        return None

# ============================================================
# Session Manager (Enhanced)
# ============================================================
class SessionManager:
    def __init__(self):
        self.sessions = {}
        self.user_contexts = {}
    
    def get_user_context(self, user_id: str) -> Dict[str, Any]:
        if user_id not in self.user_contexts:
            try:
                context_str = tool_memory_get(user_id)
                self.user_contexts[user_id] = json.loads(context_str)
            except:
                self.user_contexts[user_id] = {"prefs": {}, "recent_turns": []}
        return self.user_contexts[user_id]
    
    def update_user_pref(self, user_id: str, key: str, value: str):
        tool_memory_set(user_id, key, value)
        if user_id in self.user_contexts:
            self.user_contexts[user_id]["prefs"][key] = value
    
    def get_analyst_session(self, user_id: str) -> ChatSession:
        key = f"{user_id}_analyst"
        if key not in self.sessions:
            tools = [
                Tool(function_declarations=[
                    memory_get_declaration,
                    memory_set_declaration,
                    snapshot_declaration,
                    returns_declaration,
                    price_chart_declaration,
                    returns_chart_declaration,
                    volume_chart_declaration
                ])
            ]
            self.sessions[key] = ChatSession(user_id, ANALYST_SYSTEM, tools)
        return self.sessions[key]
    
    def get_news_session(self, user_id: str) -> ChatSession:
        key = f"{user_id}_news"
        if key not in self.sessions:
            context = self.get_user_context(user_id)
            prefs = context.get("prefs", {})
            lang = prefs.get("preferred_language", "en")
            
            custom_news_system = NEWS_SYSTEM + f"\n\nUser preferences: Language={lang}"
            tools = [Tool(google_search=GoogleSearch())]
            self.sessions[key] = ChatSession(user_id, custom_news_system, tools)
        return self.sessions[key]
    
    def get_greeter_session(self, user_id: str) -> ChatSession:
        key = f"{user_id}_greeter"
        if key not in self.sessions:
            tools = [
                Tool(function_declarations=[
                    memory_get_declaration,
                    memory_set_declaration,
                    memory_topics_declaration
                ])
            ]
            self.sessions[key] = ChatSession(user_id, GREETER_SYSTEM, tools)
        return self.sessions[key]

session_manager = SessionManager()

# ============================================================
# Routing Logic (Enhanced)
# ============================================================
def detect_affirmation(text: str) -> bool:
    text_lower = text.lower().strip()
    affirmations = [
        "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "fine",
        "please", "go ahead", "do it", "proceed", "confirm", "absolutely"
    ]
    return any(affirm in text_lower.split() for affirm in affirmations)

def detect_visualization_request(text: str) -> bool:
    """Check if user is asking for a chart or visualization"""
    text_lower = text.lower()
    viz_keywords = ["chart", "graph", "plot", "visual", "show me", "display", 
                    "visualize", "visualization", "diagram"]
    return any(kw in text_lower for kw in viz_keywords)

def extract_last_intent(user_id: str) -> Optional[str]:
    turns = MEM.recent_turns(user_id, 5)
    for turn in reversed(turns):
        if turn["role"] == "assistant":
            text = turn["text"].lower()
            if "would you like" in text or "want me to" in text:
                if "chart" in text or "graph" in text or "visual" in text:
                    if "price" in text:
                        return "price_chart"
                    elif "return" in text or "performance" in text:
                        return "returns_chart"
                    elif "volume" in text:
                        return "volume_chart"
                elif "price" in text or "snapshot" in text:
                    return "snapshot"
                elif "news" in text or "headline" in text:
                    return "news"
                elif "return" in text or "performance" in text:
                    return "returns"
            break
    return None

def route_message(text: str, user_id: str) -> tuple[str, str, Optional[dict]]:
    """Returns (response, agent_name, chart_data)"""
    text_lower = text.lower()
    
    # Handle confirmations
    if detect_affirmation(text) and len(text.split()) <= 5:
        intent = extract_last_intent(user_id)
        if intent == "snapshot":
            session = session_manager.get_analyst_session(user_id)
            resp, chart = session.send_message("Get me the current stock price snapshot for 0853.HK.")
            return resp, "analyst", chart
        elif intent == "news":
            session = session_manager.get_news_session(user_id)
            resp, chart = session.send_message("Search for and summarize latest news about MicroPort 0853.HK.")
            return resp, "news", chart
        elif intent == "returns":
            session = session_manager.get_analyst_session(user_id)
            resp, chart = session.send_message("Calculate the 1-year return for 0853.HK.")
            return resp, "analyst", chart
        elif intent == "price_chart":
            session = session_manager.get_analyst_session(user_id)
            resp, chart = session.send_message("Generate a price chart for 0853.HK for the last year.")
            return resp, "analyst", chart
        elif intent == "returns_chart":
            session = session_manager.get_analyst_session(user_id)
            resp, chart = session.send_message("Generate a returns comparison chart for 0853.HK.")
            return resp, "analyst", chart
        elif intent == "volume_chart":
            session = session_manager.get_analyst_session(user_id)
            resp, chart = session.send_message("Generate a volume chart for 0853.HK.")
            return resp, "analyst", chart
    
    # Check for visualization requests
    if detect_visualization_request(text):
        session = session_manager.get_analyst_session(user_id)
        return *session.send_message(text), "analyst"
    
    # News routing
    news_keywords = ["news", "headline", "filing", "announcement", "hkex", "latest"]
    if any(kw in text_lower for kw in news_keywords):
        session = session_manager.get_news_session(user_id)
        return *session.send_message(text), "news"
    
    # Analysis routing
    analysis_keywords = ["price", "return", "valuation", "analysis", "snapshot", "performance"]
    if any(kw in text_lower for kw in analysis_keywords):
        session = session_manager.get_analyst_session(user_id)
        return *session.send_message(text), "analyst"
    
    # Greeter for short messages
    if len(text.split()) <= 12:
        session = session_manager.get_greeter_session(user_id)
        return *session.send_message(text), "greeter"
    
    # Default to analyst
    session = session_manager.get_analyst_session(user_id)
    return *session.send_message(text), "analyst"

# ============================================================
# API Endpoints (Enhanced)
# ============================================================
@app.get("/")
async def root():
    return {
        "message": "MicroPort (0853.HK) Multi-Agent Chatbot API with Visualization",
        "version": "2.0.0",
        "features": [
            "Multi-agent conversation system",
            "Persistent memory and preferences",
            "Real-time stock data",
            "Chart generation (price, returns, volume)",
            "News search integration"
        ],
        "endpoints": {
            "POST /chat": "Send a message to the chatbot",
            "GET /memory/{user_id}": "Get user memory and preferences",
            "POST /preferences/{user_id}": "Set user preferences",
            "GET /snapshot": "Get current stock snapshot",
            "GET /chart/price": "Generate price chart",
            "GET /chart/returns": "Generate returns chart",
            "GET /chart/volume": "Generate volume chart",
            "GET /health": "Health check"
        }
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "timestamp": dt.datetime.utcnow().isoformat() + "Z",
        "visualization_enabled": plt is not None
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Main chat endpoint with visualization support"""
    try:
        user_id = request.user_id or "user-1"
        
        # Log user message
        MEM.log_turn(user_id, "user", request.message)
        
        # Route and get response with potential chart
        response, agent, chart_data = route_message(request.message, user_id)
        
        # Log assistant response
        MEM.log_turn(user_id, "assistant", response)
        
        chart_response = None
        if chart_data:
            chart_response = ChartData(**chart_data)
        
        return ChatResponse(
            response=response,
            user_id=user_id,
            timestamp=dt.datetime.utcnow().isoformat() + "Z",
            agent=agent,
            chart=chart_response
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/memory/{user_id}", response_model=MemoryResponse)
async def get_memory(user_id: str):
    """Get user memory and preferences"""
    try:
        prefs = MEM.get_prefs(user_id)
        turns = MEM.recent_turns(user_id, 10)
        
        return MemoryResponse(
            user_id=user_id,
            preferences=prefs,
            recent_turns=turns
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/preferences/{user_id}", response_model=PreferenceResponse)
async def set_preference(user_id: str, request: PreferenceRequest):
    """Set user preference"""
    try:
        session_manager.update_user_pref(user_id, request.key, request.value)
        
        return PreferenceResponse(
            success=True,
            user_id=user_id,
            key=request.key,
            value=request.value
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/snapshot", response_model=SnapshotResponse)
async def snapshot(symbol: str = HK_SYMBOL):
    """Get current stock snapshot"""
    try:
        data_str = get_stock_snapshot(symbol)
        data = json.loads(data_str)
        
        return SnapshotResponse(
            symbol=symbol,
            data=data,
            timestamp=dt.datetime.utcnow().isoformat() + "Z"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chart/price")
async def get_price_chart(
    symbol: str = HK_SYMBOL,
    period: str = "1y",
    chart_type: str = "line"
):
    """Generate and return price chart"""
    try:
        image_b64 = create_price_chart(symbol, period, chart_type)
        if not image_b64:
            raise HTTPException(status_code=500, detail="Failed to generate chart")
        
        return {
            "symbol": symbol,
            "period": period,
            "chart_type": chart_type,
            "image_base64": image_b64,
            "format": "png",
            "timestamp": dt.datetime.utcnow().isoformat() + "Z"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chart/returns")
async def get_returns_chart(symbol: str = HK_SYMBOL):
    """Generate and return returns comparison chart"""
    try:
        image_b64 = create_returns_chart(symbol)
        if not image_b64:
            raise HTTPException(status_code=500, detail="Failed to generate chart")
        
        return {
            "symbol": symbol,
            "chart_type": "returns",
            "image_base64": image_b64,
            "format": "png",
            "timestamp": dt.datetime.utcnow().isoformat() + "Z"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chart/volume")
async def get_volume_chart(symbol: str = HK_SYMBOL, period: str = "3mo"):
    """Generate and return volume chart"""
    try:
        image_b64 = create_volume_chart(symbol, period)
        if not image_b64:
            raise HTTPException(status_code=500, detail="Failed to generate chart")
        
        return {
            "symbol": symbol,
            "period": period,
            "chart_type": "volume",
            "image_base64": image_b64,
            "format": "png",
            "timestamp": dt.datetime.utcnow().isoformat() + "Z"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
# Main Entry Point
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("MicroPort (0853.HK) FastAPI Chatbot with Visualization")
    print("=" * 60)
    print(f"\nVisualization enabled: {plt is not None}")
    print("\nStarting server on http://0.0.0.0:8000")
    print("\nTo deploy with ngrok:")
    print("  1. Install ngrok: https://ngrok.com/download")
    print("  2. Run: ngrok http 8000")
    print("  3. Use the ngrok URL to access the API")
    print("\nAPI Documentation: http://localhost:8000/docs")
    print("\nNew Features:")
    print("  - Price charts (line/candlestick)")
    print("  - Returns comparison charts")
    print("  - Volume analysis charts")
    print("  - Charts returned as base64 encoded images")
    print("=" * 60)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
