import os
from typing import NotRequired, TypedDict

import dotenv
import streamlit as st

from coder.core.agent import Agent
from coder.core.context import Role
from coder.engine.google import GoogleEngine
from coder.tool.file import DirectoryTree, ReadFile
from coder.tool.search import RegexSearch

dotenv.load_dotenv()


class ChatMessage(TypedDict):
    role: str
    content: str
    kind: NotRequired[str]
    source: NotRequired[str]
    duration_seconds: NotRequired[float]
    input_tokens: NotRequired[int | None]
    output_tokens: NotRequired[int | None]


class PendingMetrics(TypedDict):
    duration_seconds: float
    input_tokens: int | None
    output_tokens: int | None
    handled_response_count: int


def create_agent(model: str, mode: str) -> Agent:
    tools = [RegexSearch(), ReadFile()] if mode == "tools" else []
    return Agent(
        system_prompt="You are a helpful coding assistant. Remember you can call multiple tools at once.",
        engine=GoogleEngine(model=model),
        tools=tools,
        max_loops=50,
    )


def render_message(message: ChatMessage) -> None:
    if message.get("kind") == "retrieval":
        with st.chat_message("assistant", avatar="📄"):
            st.caption(f"Retrieved fragment · {message.get('source', 'Unknown source')}")
            st.markdown(message["content"])
    elif message.get("kind") == "tool":
        with st.chat_message("assistant", avatar="🛠️"):
            st.markdown(message["content"])
    else:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "duration_seconds" in message:
                input_count = message.get("input_tokens")
                token_count = message.get("output_tokens")
                input_label = f"{input_count} input" if input_count is not None else "input unavailable"
                output_label = f"{token_count} output" if token_count is not None else "output unavailable"
                token_label = f"{input_label} / {output_label} tokens"
                st.caption(f"{message['duration_seconds']:.2f}s · {token_label}")


st.set_page_config(page_title="Agent", page_icon="💻")
st.title("Agent")

with st.sidebar:
    st.header("Settings")
    model = st.text_input(
        "Google Gemini model",
        value="gemini-3.5-flash-lite",
        help="Enter a Google Gemini model ID, for example gemini-2.5-flash.",
    ).strip()
    mode = st.radio("Mode", ["nothing", "rag", "tools"])
    st.caption("Changing the model or mode starts a new conversation.")
    api_key_available = bool(os.environ.get("GOOGLE_API_KEY"))
    if not api_key_available:
        st.warning("Set GOOGLE_API_KEY in .env to send messages.")

if not model.startswith("gemini-") or model == "gemini-":
    st.error("Enter a Gemini model ID beginning with 'gemini-'.")
    st.stop()

if st.session_state.get("active_settings") != (model, mode):
    st.session_state.active_settings = (model, mode)
    st.session_state.agent = None
    st.session_state.messages = []

for message in st.session_state.messages:
    render_message(message)

if prompt := st.chat_input("Ask the agent...", disabled=not api_key_available):
    user_message: ChatMessage = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    if st.session_state.agent is None:
        st.session_state.agent = create_agent(model, mode)

    agent_prompt = prompt
    if mode == "rag":
        from coder.vector import CHROMA_CLIENT

        with st.spinner("Searching your documents..."):
            documents = CHROMA_CLIENT.similarity_search(prompt, k=5)

        fragments = []
        for document in documents:
            fragment: ChatMessage = {
                "role": "assistant",
                "kind": "retrieval",
                "source": document.metadata.get("source", "Unknown source"),
                "content": document.page_content,
            }
            fragments.append(fragment)
            st.session_state.messages.append(fragment)
            render_message(fragment)

        if fragments:
            context = "\n\n".join(f"Source: {fragment['source']}\n{fragment['content']}" for fragment in fragments)
            agent_prompt = f"{prompt}\n\nUse the following retrieved document fragments as context:\n\n{context}"

    events: list[ChatMessage] = []
    pending_metrics: PendingMetrics = {
        "duration_seconds": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "handled_response_count": 0,
    }

    def buffer_tool_only_response(engine: GoogleEngine) -> None:
        if engine.response_count <= pending_metrics["handled_response_count"]:
            return

        if not engine.last_response_has_text:
            if engine.last_response_duration is not None:
                pending_metrics["duration_seconds"] += engine.last_response_duration
            if engine.last_input_tokens is None or pending_metrics["input_tokens"] is None:
                pending_metrics["input_tokens"] = None
            else:
                pending_metrics["input_tokens"] += engine.last_input_tokens
            if engine.last_output_tokens is None or pending_metrics["output_tokens"] is None:
                pending_metrics["output_tokens"] = None
            else:
                pending_metrics["output_tokens"] += engine.last_output_tokens

        pending_metrics["handled_response_count"] = engine.response_count

    def collect_response(role: Role, content: str, _: object) -> None:
        if role == Role.MODEL and content:
            engine = st.session_state.agent.engine
            event: ChatMessage = {"role": "assistant", "content": content}
            if isinstance(engine, GoogleEngine):
                if engine.response_count > pending_metrics["handled_response_count"]:
                    combined_duration = pending_metrics["duration_seconds"] + (engine.last_response_duration or 0)
                    combined_input_tokens = (
                        None
                        if pending_metrics["input_tokens"] is None or engine.last_input_tokens is None
                        else pending_metrics["input_tokens"] + engine.last_input_tokens
                    )
                    combined_output_tokens = (
                        None
                        if pending_metrics["output_tokens"] is None or engine.last_output_tokens is None
                        else pending_metrics["output_tokens"] + engine.last_output_tokens
                    )
                    event["duration_seconds"] = combined_duration
                    event["input_tokens"] = combined_input_tokens
                    event["output_tokens"] = combined_output_tokens
                    pending_metrics["duration_seconds"] = 0.0
                    pending_metrics["input_tokens"] = 0
                    pending_metrics["output_tokens"] = 0
                    pending_metrics["handled_response_count"] = engine.response_count
            events.append(event)
        elif role == Role.TOOL_RESULT and content:
            engine = st.session_state.agent.engine
            if isinstance(engine, GoogleEngine):
                buffer_tool_only_response(engine)
            events.append({"role": "assistant", "kind": "tool", "content": content})

    st.session_state.agent.per_message_callback = collect_response
    with st.spinner("Agent is working..."):
        st.session_state.agent.run(agent_prompt)

    if not any(event["role"] == "assistant" and "kind" not in event for event in events):
        events.append({"role": "assistant", "content": "No text response was returned."})

    for event in events:
        st.session_state.messages.append(event)
        render_message(event)
