from dotenv import load_dotenv
from openai import OpenAI
import json
import requests
import os
import subprocess

load_dotenv()

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")

client = OpenAI(
    base_url="http://localhost:11434/v1/",
    api_key="ollama"
)

# ------------------ TOOLS ------------------

def get_weather(city: str):
    try:
        url = f"https://wttr.in/{city}?format=%C+%t"
        response = requests.get(url, timeout=10)

        if response.status_code == 200:
            return f"The weather in {city} is {response.text}"

        return "Unable to fetch weather data."

    except Exception as e:
        return f"Weather tool error: {str(e)}"


def get_stock_price(symbol: str):
    """
    Uses Finnhub Quote API
    """
    try:
        if not FINNHUB_API_KEY:
            return "FINNHUB_API_KEY not found in .env file."

        ticker_map = {
            "apple": "AAPL",
            "microsoft": "MSFT",
            "google": "GOOGL",
            "amazon": "AMZN",
            "tesla": "TSLA",
            "nvidia": "NVDA",
            "meta": "META"
        }

        symbol = ticker_map.get(symbol.lower(), symbol.upper())

        url = "https://finnhub.io/api/v1/quote"
        params = {
            "symbol": symbol,
            "token": FINNHUB_API_KEY
        }

        response = requests.get(url, params=params, timeout=10)

        if response.status_code != 200:
            return f"Unable to fetch stock data for {symbol}. Status code: {response.status_code}"

        data = response.json()

        if not data or data.get("c") in [None, 0]:
            return f"Stock data not found for {symbol}"

        current = data.get("c")
        change = data.get("d", 0)
        percent = data.get("dp", 0)
        high = data.get("h")
        low = data.get("l")
        open_price = data.get("o")
        prev_close = data.get("pc")

        return (
            f"{symbol}: ${current:.2f} "
            f"({change:+.2f}, {percent:+.2f}%) | "
            f"Open: ${open_price:.2f}, High: ${high:.2f}, Low: ${low:.2f}, Prev Close: ${prev_close:.2f}"
        )

    except Exception as e:
        return f"Stock tool error: {str(e)}"


def run_command(cmd: str):
    """
    Safe command runner
    """
    allowed_commands = ["dir", "echo"]

    try:
        parts = cmd.strip().split()
        if not parts:
            return "Empty command."

        base = parts[0].lower()

        if base not in allowed_commands:
            return f"Command '{base}' is not allowed."

        result = subprocess.check_output(
            cmd,
            shell=True,
            text=True,
            stderr=subprocess.STDOUT
        )
        return result.strip()

    except Exception as e:
        return f"Command tool error: {str(e)}"


available_tools = {
    "get_weather": get_weather,
    "get_stock_price": get_stock_price,
    "run_command": run_command
}

# ------------------ SYSTEM PROMPT ------------------

SYSTEM_PROMPT = """
You are a helpful AI assistant.

You work in four modes:

1. plan
2. action
3. observe
4. output

Rules:
- Always think step by step.
- Perform only one step at a time.
- Follow JSON format strictly.
- If tool output is received in an observe step, use it to produce the final answer.
- For stock price queries, use get_stock_price.
- For weather queries, use get_weather.
- For allowed system command queries, use run_command.
- Always return ONLY a valid JSON object.

Output JSON Format:

{
    "step":"plan|action|output",
    "content":"text",
    "function":"tool name if action",
    "input":"tool input if action"
}
"""

# ------------------ AGENT FUNCTION ------------------

def run_agent(user_query: str, chat_history=None, max_steps=10):
    """
    Runs the agent for one user query.

    Returns:
        {
            "final_answer": str,
            "trace": [list of step dicts]
        }
    """
    if chat_history is None:
        chat_history = []

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # old conversation
    for item in chat_history:
        messages.append(item)

    # current user query
    messages.append({"role": "user", "content": user_query})

    trace = []

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model="qwen2.5-coder:3b",
            response_format={"type": "json_object"},
            messages=messages
        )

        raw_response = response.choices[0].message.content

        try:
            parsed_response = json.loads(raw_response)
        except Exception:
            return {
                "final_answer": f"Invalid JSON from model:\n{raw_response}",
                "trace": trace
            }

        messages.append({"role": "assistant", "content": raw_response})
        trace.append(parsed_response)

        step = parsed_response.get("step")

        if step == "plan":
            continue

        elif step == "action":
            tool_name = parsed_response.get("function")
            tool_input = parsed_response.get("input")

            if tool_name not in available_tools:
                return {
                    "final_answer": f"Tool '{tool_name}' not found.",
                    "trace": trace
                }

            output = available_tools[tool_name](tool_input)

            observe_msg = {
                "step": "observe",
                "output": output
            }

            trace.append(observe_msg)

            messages.append({
                "role": "user",
                "content": json.dumps(observe_msg)
            })

            continue

        elif step == "output":
            return {
                "final_answer": parsed_response.get("content", ""),
                "trace": trace
            }

    return {
        "final_answer": "Too many reasoning steps.",
        "trace": trace
    }