"""
MicroPort (0853.HK) multi-agent chatbot built with Google's Agent Development Kit (ADK)
with **persistent memory** and an **interactive Streamlit UI**.

Agents:
  1) GreeterAgent – handles greetings/short messages
  2) AnalystAgent – analytical Q&A (stock-analyst style)
  3) NewsAgent – recent news / HKEX filings (via Google Search tool)

Memory:
  - SQLite-backed user memory (preferences + last N turns)
  - Tools: memory_get, memory_set, memory_recent_topics (usable by all agents)

UI:
  - Streamlit chat with: quick actions (Snapshot / 1Y Return / Headlines),
    memory panel (view/update prefs), and a price chart (6M) for 0853.HK.

Installation:
  pip install google-genai yfinance streamlit python-dotenv

Setup:
  export GOOGLE_API_KEY=your_api_key_here

Run (CLI):
  python microport_adk_bot.py --once "Latest news on 0853.HK?"

Run (UI):
  streamlit run microport_adk_bot.py

Notes:
- This is NOT financial advice. Market data may be delayed.
- Swap yfinance with a production market-data provider as needed.
"""
from __future__ import annotations
import os
import sqlite3
import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import uuid
import json

# ===== Google GenAI imports (correct ADK imports) =====
try:
    from google import genai
    from google.genai import types
    from google.genai.types import Tool, FunctionDeclaration, GoogleSearch
except ImportError as e:
    print(f"Error importing google-genai: {e}")
    print("Install with: pip install google-genai")
    exit(1)

# ===== Optional market data via yfinance =====
try:
    import yfinance as yf
except Exception:
    yf = None

HK_SYMBOL = "0853.HK"  # MicroPort Scientific on HKEX
DB_PATH = os.getenv("ADK_MEM_DB", "./microport_memory.db")

# Initialize Google GenAI client
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    print("ERROR: GOOGLE_API_KEY environment variable not set!")
    print("Get your key from: https://aistudio.google.com/app/apikey")
    exit(1)

client = genai.Client(api_key=API_KEY)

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
# Tool Functions (Python implementations)
# ============================================================

def tool_memory_get(user_id: str) -> str:
    """Return user preferences and last 10 turns for personalization."""
    result = {
        "user_id": user_id,
        "prefs": MEM.get_prefs(user_id),
        "recent_turns": MEM.recent_turns(user_id, 10),
    }
    return json.dumps(result)

def tool_memory_set(user_id: str, key: str, value: str) -> str:
    """Persist a user preference or note."""
    MEM.set_pref(user_id, key, value)
    result = {"ok": True, "user_id": user_id, "key": key, "value": value}
    return json.dumps(result)

def tool_memory_recent_topics(user_id: str) -> str:
    """Extract recent topics from conversation history."""
    turns = MEM.recent_turns(user_id, 12)
    topics = []
    for t in turns:
        txt = t["text"].lower()
        if "news" in txt or "headline" in txt or "filing" in txt:
            topics.append("news")
        if "price" in txt or "%" in txt or "return" in txt or "valuation" in txt:
            topics.append("analysis")
    # Remove duplicates while preserving order
    seen, uniq = set(), []
    for x in topics:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    result = {"user_id": user_id, "topics": uniq}
    return json.dumps(result)

def get_stock_snapshot(symbol: str = HK_SYMBOL) -> str:
    """Get current stock snapshot data."""
    if yf is None:
        return json.dumps({
            "symbol": symbol,
            "error": "yfinance not available in this environment.",
            "hint": "Swap this with your real-time data provider.",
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
            "disclaimer": "For education only; not investment advice.",
        }
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"symbol": symbol, "error": str(e)})

def get_historical_returns(symbol: str = HK_SYMBOL, period: str = "5y") -> str:
    """Calculate historical returns for a given period."""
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

# ============================================================
# Tool Declarations for Google GenAI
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
    description="Persist a user preference or note (e.g., preferred_language='en', risk_profile='conservative').",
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
    description="Extract recent topics from conversation history for routing hints.",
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
    description="Get current stock price and market data snapshot for MicroPort (0853.HK).",
    parameters={
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Stock symbol (default: 0853.HK)"}
        }
    }
)

returns_declaration = FunctionDeclaration(
    name="get_historical_returns",
    description="Calculate historical returns for a given time period.",
    parameters={
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Stock symbol (default: 0853.HK)"},
            "period": {"type": "string", "description": "Time period (1y, 5y, etc.)"}
        }
    }
)

# Tool mapping for function execution
TOOL_FUNCTIONS = {
    "memory_get": tool_memory_get,
    "memory_set": tool_memory_set,
    "memory_recent_topics": tool_memory_recent_topics,
    "get_stock_snapshot": get_stock_snapshot,
    "get_historical_returns": get_historical_returns,
}

# ============================================================
# Agent Configurations
# ============================================================

GREETER_SYSTEM = """You are a concise, friendly concierge for a MicroPort stock bot.
If the user greets or writes something short (<= 12 tokens), reply briefly.
If they ask anything about price, news, filings, valuation, or analysis, explain that you can help with that and provide a helpful response or guide them.
Always call memory_get at the beginning to respect user preferences (e.g., preferred_language).
Keep answers under 2 sentences unless asked to elaborate.

IMPORTANT: If you ask the user if they want something (e.g., "Would you like me to fetch the latest price?") and they respond with affirmations like "yes", "ok", "sure", "please", "do it", then you MUST actually perform that action using the available tools."""

ANALYST_SYSTEM = """You are a cautious sell-side style analyst for MicroPort (HKEX:0853).
Before answering, call memory_get to load preferences and recent turns.
Use tools (get_stock_snapshot, get_historical_returns) for numeric facts and state dates/currencies clearly.
Provide scenario-based reasoning and mention risks (FX, policy, competition, leverage, regulatory) when relevant.
End with: "This is not investment advice."
If the user asks to remember a preference (language, risk profile), call memory_set.

IMPORTANT: If you ask the user if they want something (e.g., "Would you like me to check the current price?") and they respond with affirmations like "yes", "ok", "sure", "please", "do it", then you MUST actually call the appropriate tool (get_stock_snapshot or get_historical_returns) to fetch the data and provide the information."""

NEWS_SYSTEM = """You specialize in fresh news about MicroPort Scientific (00853.HK).
Use web search to find recent information from the last 90 days, prioritizing HKEX filings, Reuters, Bloomberg, and company IR.
Provide a concise digest with dates (YYYY-MM-DD) and source information.
End with: "Sources from search results. Not investment advice."

Search for queries like: "MicroPort 0853.HK news", "MicroPort Scientific HKEX filings", "MicroPort earnings"

IMPORTANT: If you ask the user if they want something and they respond with affirmations like "yes", "ok", "sure", "please", "do it", then you MUST actually perform the web search and provide the news summary."""

# ============================================================
# Chat Session Manager
# ============================================================
class ChatSession:
    def __init__(self, user_id: str, system_instruction: str, tools: List[Tool]):
        self.user_id = user_id
        self.system_instruction = system_instruction
        self.tools = tools
        self.history = []
        self.pending_action = None  # Track pending actions
    
    def send_message(self, message: str, model: str = "gemini-2.0-flash-exp") -> str:
        """Send a message and handle tool calls."""
        # Enhanced system instruction to handle confirmations
        enhanced_system = self.system_instruction + """

CONVERSATION CONTEXT AWARENESS:
- Review the last message in the conversation history before responding
- If your previous message asked "Would you like me to..." or similar, and the user responds with "yes", "ok", "sure", "please", "go ahead", or similar affirmations, DO NOT just say "ok" - actually perform the action by calling the appropriate tool
- The conversation history contains the full context - use it to understand what action was proposed"""

        self.history.append(types.Content(role="user", parts=[types.Part(text=message)]))
        
        config = types.GenerateContentConfig(
            system_instruction=enhanced_system,
            tools=self.tools,
            temperature=0.7,
        )
        
        max_iterations = 5
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=self.history,
                    config=config
                )
                
                # Check if response has function calls
                has_function_call = False
                function_responses = []
                
                for part in response.candidates[0].content.parts:
                    if hasattr(part, 'function_call') and part.function_call:
                        has_function_call = True
                        fc = part.function_call
                        func_name = fc.name
                        func_args = dict(fc.args) if fc.args else {}
                        
                        # Add user_id if not present and function expects it
                        if func_name in ["memory_get", "memory_set", "memory_recent_topics"]:
                            if "user_id" not in func_args:
                                func_args["user_id"] = self.user_id
                        
                        # Execute the function
                        if func_name in TOOL_FUNCTIONS:
                            result = TOOL_FUNCTIONS[func_name](**func_args)
                            function_responses.append(
                                types.Part(function_response=types.FunctionResponse(
                                    name=func_name,
                                    response={"result": result}
                                ))
                            )
                
                # Add assistant's response to history
                self.history.append(response.candidates[0].content)
                
                if has_function_call:
                    # Add function responses to history
                    self.history.append(types.Content(
                        role="user",
                        parts=function_responses
                    ))
                    continue  # Loop back to get final response
                else:
                    # Extract text response
                    text_response = ""
                    for part in response.candidates[0].content.parts:
                        if hasattr(part, 'text') and part.text:
                            text_response += part.text
                    return text_response
                    
            except Exception as e:
                return f"Error: {str(e)}"
        
        return "Max iterations reached without final response."

# ============================================================
# Session Manager
# ============================================================
class SessionManager:
    def __init__(self):
        self.sessions = {}
        self.user_contexts = {}  # Store user preferences separately
    
    def get_user_context(self, user_id: str) -> Dict[str, Any]:
        """Get cached user context to avoid tool calls in news agent."""
        if user_id not in self.user_contexts:
            try:
                context_str = tool_memory_get(user_id)
                self.user_contexts[user_id] = json.loads(context_str)
            except:
                self.user_contexts[user_id] = {"prefs": {}, "recent_turns": []}
        return self.user_contexts[user_id]
    
    def update_user_pref(self, user_id: str, key: str, value: str):
        """Update user preference and cache."""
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
                    returns_declaration
                ])
            ]
            self.sessions[key] = ChatSession(user_id, ANALYST_SYSTEM, tools)
        return self.sessions[key]
    
    def get_news_session(self, user_id: str) -> ChatSession:
        key = f"{user_id}_news"
        if key not in self.sessions:
            # Get user preferences upfront to include in system instruction
            context = self.get_user_context(user_id)
            prefs = context.get("prefs", {})
            lang = prefs.get("preferred_language", "en")
            
            # Customize system instruction with preferences
            custom_news_system = NEWS_SYSTEM + f"\n\nUser preferences: Language={lang}"
            
            # News agent uses ONLY Google Search (no function calling)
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
# Context-Aware Router with Confirmation Handling
# ============================================================

def detect_affirmation(text: str) -> bool:
    """Check if the message is an affirmation/confirmation."""
    text_lower = text.lower().strip()
    affirmations = [
        "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "fine",
        "please", "go ahead", "do it", "proceed", "confirm", "absolutely",
        "definitely", "of course", "right", "correct", "affirmative"
    ]
    return any(affirm in text_lower.split() for affirm in affirmations)

def extract_last_intent(user_id: str) -> Optional[str]:
    """Extract the last intent from conversation history."""
    turns = MEM.recent_turns(user_id, 5)
    for turn in reversed(turns):
        if turn["role"] == "assistant":
            text = turn["text"].lower()
            # Check if assistant asked about an action
            if "would you like" in text or "want me to" in text or "shall i" in text:
                if "price" in text or "snapshot" in text:
                    return "snapshot"
                elif "news" in text or "headline" in text or "search" in text:
                    return "news"
                elif "return" in text or "performance" in text:
                    return "returns"
            break
    return None

def route_message(text: str, user_id: str) -> str:
    """Smart routing with confirmation handling."""
    text_lower = text.lower()
    
    # Check if this is a confirmation to a previous question
    if detect_affirmation(text) and len(text.split()) <= 5:
        intent = extract_last_intent(user_id)
        if intent == "snapshot":
            # User confirmed they want price snapshot
            session = session_manager.get_analyst_session(user_id)
            return session.send_message("Get me the current stock price snapshot for 0853.HK with all key metrics.", model="gemini-2.0-flash-exp")
        elif intent == "news":
            # User confirmed they want news
            session = session_manager.get_news_session(user_id)
            return session.send_message("Search for and summarize the latest news about MicroPort 0853.HK from the past 30 days.")
        elif intent == "returns":
            # User confirmed they want returns
            session = session_manager.get_analyst_session(user_id)
            return session.send_message("Calculate the 1-year return for 0853.HK.", model="gemini-2.0-flash-exp")
    
    # Check for preference setting requests
    if "remember" in text_lower or "set preference" in text_lower or "save" in text_lower:
        # Extract key-value if possible
        if "language" in text_lower:
            for lang in ["en", "zh-HK", "chinese", "english"]:
                if lang in text_lower:
                    session_manager.update_user_pref(user_id, "preferred_language", "zh-HK" if "zh" in lang or "chinese" in lang else "en")
                    return f"Preference saved: language set to {lang}"
        if "risk" in text_lower:
            for risk in ["conservative", "balanced", "aggressive"]:
                if risk in text_lower:
                    session_manager.update_user_pref(user_id, "risk_profile", risk)
                    return f"Preference saved: risk profile set to {risk}"
    
    # Check for news-related keywords
    news_keywords = ["news", "headline", "filing", "announcement", "hkex", "latest", "recent"]
    if any(kw in text_lower for kw in news_keywords):
        session = session_manager.get_news_session(user_id)
        return session.send_message(text)
    
    # Check for analysis keywords
    analysis_keywords = ["price", "return", "valuation", "analysis", "snapshot", "performance", "%", "market cap"]
    if any(kw in text_lower for kw in analysis_keywords):
        session = session_manager.get_analyst_session(user_id)
        return session.send_message(text, model="gemini-2.0-flash-exp")
    
    # Default to greeter for short messages or greetings
    if len(text.split()) <= 12:
        session = session_manager.get_greeter_session(user_id)
        return session.send_message(text)
    
    # For longer messages without clear keywords, use analyst
    session = session_manager.get_analyst_session(user_id)
    return session.send_message(text)

def run_message(text: str, user_id: str = "user-1") -> str:
    """Main entry point for processing messages."""
    # Log user turn
    MEM.log_turn(user_id, "user", text)
    
    # Route and get response
    response = route_message(text, user_id)
    
    # Log assistant turn
    if response:
        MEM.log_turn(user_id, "assistant", response)
    
    return response

# ============================================================
# Streamlit UI
# ============================================================
try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except Exception:
    STREAMLIT_AVAILABLE = False

def streamlit_ui():
    st.set_page_config(page_title="MicroPort HKEX Chatbot", page_icon="📈", layout="wide")
    st.title("MicroPort (0853.HK) — Multi-Agent Chatbot")
    st.caption("Greeter • Analyst • News | with memory & charting | Not investment advice")

    # Initialize session state
    if "user_id" not in st.session_state:
        st.session_state.user_id = "user-1"
    if "history" not in st.session_state:
        st.session_state.history = []

    # Sidebar
    with st.sidebar:
        st.subheader("Preferences")
        user_id = st.text_input("User ID", value=st.session_state.user_id)
        lang = st.selectbox("Preferred language", ["en", "zh-HK"], index=0)
        risk = st.selectbox("Risk profile", ["balanced", "conservative", "aggressive"], index=0)
        
        if st.button("Save preferences"):
            tool_memory_set(user_id, "preferred_language", lang)
            tool_memory_set(user_id, "risk_profile", risk)
            st.success("Preferences saved")
            st.session_state.user_id = user_id

        st.markdown("---")
        st.subheader("Quick Actions")
        q1 = st.button("📊 Snapshot")
        q2 = st.button("📈 1Y Return")
        q3 = st.button("📰 Latest Headlines")

        st.markdown("---")
        st.subheader("Price Chart (6M)")
        if yf is None:
            st.info("yfinance unavailable — chart disabled")
        else:
            try:
                tk = yf.Ticker(HK_SYMBOL)
                hist = tk.history(period="6mo")
                if hist is not None and not hist.empty:
                    st.line_chart(hist["Close"], height=180)
                else:
                    st.info("No price history available")
            except Exception as e:
                st.error(f"Chart error: {e}")

        st.markdown("---")
        st.subheader("Memory Preview")
        try:
            mem_data = json.loads(tool_memory_get(user_id))
            st.json(mem_data)
        except Exception as e:
            st.error(f"Memory error: {e}")

    # Handle quick actions
    if q1:
        msg = "Give me a concise price snapshot for 0853.HK (HKD), with date/time."
        with st.spinner("Processing..."):
            reply = run_message(msg, user_id=user_id)
        st.session_state.history.append({"role": "user", "text": msg})
        st.session_state.history.append({"role": "assistant", "text": reply})
        st.rerun()
    
    if q2:
        msg = "What is the 1-year total return for 0853.HK?"
        with st.spinner("Processing..."):
            reply = run_message(msg, user_id=user_id)
        st.session_state.history.append({"role": "user", "text": msg})
        st.session_state.history.append({"role": "assistant", "text": reply})
        st.rerun()
    
    if q3:
        msg = "Summarize the latest news and HKEX filings for MicroPort (00853.HK) from the last 30 days."
        with st.spinner("Processing..."):
            reply = run_message(msg, user_id=user_id)
        st.session_state.history.append({"role": "user", "text": msg})
        st.session_state.history.append({"role": "assistant", "text": reply})
        st.rerun()

    # Display chat history
    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["text"])

    # Chat input
    if prompt := st.chat_input("Ask about MicroPort…"):
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply = run_message(prompt, user_id=user_id)
            st.markdown(reply)
        
        st.session_state.history.append({"role": "user", "text": prompt})
        st.session_state.history.append({"role": "assistant", "text": reply})

# ============================================================
# Main Entry Point
# ============================================================
if __name__ == "__main__":
    if STREAMLIT_AVAILABLE and len(os.sys.argv) == 1:
        # Running via streamlit
        streamlit_ui()
    else:
        # CLI mode
        import argparse
        parser = argparse.ArgumentParser(description="MicroPort chatbot with memory & UI")
        parser.add_argument("--once", help="Send one prompt then exit", default=None)
        args = parser.parse_args()

        if args.once:
            print(run_message(args.once))
        else:
            print("Type a message (Ctrl+C to quit):")
            try:
                while True:
                    msg = input("you> ").strip()
                    if not msg:
                        continue
                    print("bot>", run_message(msg))
            except KeyboardInterrupt:
                print("\nBye!")