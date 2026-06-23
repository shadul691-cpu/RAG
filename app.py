import streamlit as st
import os
from dotenv import load_dotenv
from agent_core import run_agent

load_dotenv()

# ------------------ PAGE CONFIG ------------------

st.set_page_config(
    page_title="Agentic AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# ------------------ CUSTOM CSS ------------------

st.markdown("""
<style>
/* Main app width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1100px;
}

/* Header styling */
.main-title {
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 0.2rem;
}

.sub-title {
    color: #666;
    margin-bottom: 1.4rem;
    font-size: 1rem;
}

/* Small cards */
.info-card {
    background-color: #f7f7f8;
    border: 1px solid #e6e6e6;
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 12px;
}

/* Trace step block */
.trace-step {
    background-color: #f8f9fb;
    border: 1px solid #e7eaf0;
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 10px;
}

.trace-title {
    font-weight: 700;
    margin-bottom: 6px;
}

/* Sidebar tweaks */
section[data-testid="stSidebar"] {
    border-right: 1px solid #ececec;
}
</style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------

st.markdown('<div class="main-title">🤖 Agentic AI Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Weather • Stocks • Safe Commands using Ollama + Finnhub + Streamlit</div>',
    unsafe_allow_html=True
)

# ------------------ SIDEBAR ------------------

with st.sidebar:
    st.header("⚙️ Settings")

    finnhub_key = os.getenv("FINNHUB_API_KEY")

    if finnhub_key:
        st.success("Finnhub API key loaded")
    else:
        st.error("FINNHUB_API_KEY missing in .env")

    st.info("Make sure Ollama is running on localhost:11434")

    show_trace = st.toggle("Show reasoning trace", value=True)

    st.markdown("---")
    st.subheader("💡 Example prompts")

    example_prompts = [
        "What is Tesla stock price?",
        "What is Google stock price?",
        "What is the weather in Mumbai?",
        "What is the weather in Hyderabad?",
        "echo hello",
        "dir"
    ]

    for prompt in example_prompts:
        st.markdown(f"- {prompt}")

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_messages = []
        st.rerun()

# ------------------ SESSION STATE ------------------

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

# ------------------ HELPER TO RENDER TRACE ------------------

def render_trace(trace):
    """
    Renders plan/action/observe/output nicely instead of raw JSON.
    """
    if not trace:
        st.write("No reasoning trace available.")
        return

    for item in trace:
        step = item.get("step", "").lower()

        if step == "plan":
            st.markdown(
                f"""
                <div class="trace-step">
                    <div class="trace-title">🧠 Plan</div>
                    <div>{item.get("content", "")}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        elif step == "action":
            st.markdown(
                f"""
                <div class="trace-step">
                    <div class="trace-title">🛠️ Action</div>
                    <div><b>Tool:</b> {item.get("function", "")}</div>
                    <div><b>Input:</b> {item.get("input", "")}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        elif step == "observe":
            st.markdown(
                f"""
                <div class="trace-step">
                    <div class="trace-title">👀 Observation</div>
                    <div>{item.get("output", "")}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        elif step == "output":
            st.markdown(
                f"""
                <div class="trace-step">
                    <div class="trace-title">🤖 Final Output Step</div>
                    <div>{item.get("content", "")}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:
            st.json(item)

# ------------------ DISPLAY OLD CHAT ------------------

for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # show trace only for assistant messages if available
        if msg["role"] == "assistant" and msg.get("trace") and show_trace:
            with st.expander("View reasoning trace"):
                render_trace(msg["trace"])

# ------------------ CHAT INPUT ------------------

user_prompt = st.chat_input("Ask about weather, stock prices, or safe commands...")

if user_prompt:
    # Save and display user message
    st.session_state.chat_messages.append({
        "role": "user",
        "content": user_prompt
    })

    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Prepare history for agent (exclude trace metadata)
    chat_history_for_agent = []
    for msg in st.session_state.chat_messages[:-1]:  # all previous messages except current prompt
        if msg["role"] in ["user", "assistant"]:
            chat_history_for_agent.append({
                "role": msg["role"],
                "content": msg["content"]
            })

    # Run agent and show assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = run_agent(user_prompt, chat_history=chat_history_for_agent)

        final_answer = result.get("final_answer", "No response generated.")
        trace = result.get("trace", [])

        st.markdown(final_answer)

        if show_trace:
            with st.expander("View reasoning trace"):
                render_trace(trace)

    # Save assistant response
    st.session_state.chat_messages.append({
        "role": "assistant",
        "content": final_answer,
        "trace": trace
    })