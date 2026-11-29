"""Streamlit application for the Datheon AI Chatbot (Task‑04).

The app provides a minimal, clean UI:
- Sidebar with title and a *Clear chat* button.
- Main area showing the conversation using ``st.chat_message`` (fallback to
  ``st.markdown`` when unavailable).
- Input box at the bottom via ``st.chat_input`` (or ``st.text_input``) that
  triggers a call to the ``chatbot`` wrapper defined in ``src/chatbot.py``.
- While the answer is being generated a spinner is displayed.
- Source citations are rendered below each assistant response.
"""

import os
import streamlit as st

# Import the singleton ``chatbot`` instance from the wrapper module.
from src.chatbot import chatbot  # type: ignore

# ---------------------------------------------------------------------------
# Streamlit configuration – make the UI deterministic across reruns.
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Datheon AI Chatbot", page_icon=":robot_face:")

# ---------------------------------------------------------------------------
# Sidebar – project info and Clear button.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Datheon AI Chatbot")
    st.markdown(
        "Ask questions about the company's policy documents. "
        "The answers are grounded in the indexed source files."
    )
    if st.button("Clear chat"):
        # Reset the session state storing the message list.
        if "messages" in st.session_state:
            del st.session_state["messages"]
        st.experimental_rerun()

# ---------------------------------------------------------------------------
# Initialise session state for conversation history.
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# ---------------------------------------------------------------------------
# Helper to render a single message (user or assistant).
# ---------------------------------------------------------------------------
def render_message(role: str, content: str, sources: list | None = None) -> None:
    """Render a chat bubble.

    Parameters
    ----------
    role: str
        Either ``"user"`` or ``"assistant"``.
    content: str
        Message text.
    sources: list | None
        Optional list of ``{"source": str, "page": int}`` dictionaries.
    """
    # Use the newer chat_message API if available (Streamlit >=1.30).
    if hasattr(st, "chat_message"):
        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant" and sources:
                src_md = "**Sources:**\n" + "\n".join(
                    f"- {s['source']} (Page {s['page']})" for s in sources
                )
                st.markdown(src_md)
    else:
        # Fallback rendering – prefix with role.
        st.markdown(f"**{role.title()}:** {content}")
        if role == "assistant" and sources:
            src_md = "**Sources:**\n" + "\n".join(
                f"- {s['source']} (Page {s['page']})" for s in sources
            )
            st.markdown(src_md)

# ---------------------------------------------------------------------------
# Display the conversation history.
# ---------------------------------------------------------------------------
for msg in st.session_state["messages"]:
    render_message(msg["role"], msg["content"], msg.get("sources"))

# ---------------------------------------------------------------------------
# Input handling – ``st.chat_input`` is preferred, fall back to ``st.text_input``.
# ---------------------------------------------------------------------------
if hasattr(st, "chat_input"):
    user_query = st.chat_input("Ask a question about the documents")
else:
    user_query = st.text_input("Ask a question", key="input")
    # ``st.text_input`` does not provide a submit event – we use a button.
    if st.button("Send"):
        pass  # ``user_query`` will be processed below.

if user_query:
    # Append the user message to history.
    st.session_state["messages"].append({"role": "user", "content": user_query})
    render_message("user", user_query)

    # Call the RAG backend – show a spinner while waiting.
    with st.spinner("Thinking…"):
        result = chatbot.answer_question(user_query)

    # Extract answer and sources.
    answer = result.get("answer", "")
    sources = result.get("sources", [])
    # Append assistant response.
    st.session_state["messages"].append({"role": "assistant", "content": answer, "sources": sources})
    render_message("assistant", answer, sources)
