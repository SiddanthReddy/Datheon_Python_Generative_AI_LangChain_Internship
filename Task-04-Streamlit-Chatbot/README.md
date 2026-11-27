# Task 04 – Streamlit Chatbot

## 1. Project Overview
Task 04 focuses on building an interactive, real-time conversational AI application using Streamlit and LangChain. The project provides an intuitive web-based chat interface allowing users to converse naturally with a Large Language Model (LLM) powered by LangChain orchestration.

## 2. Problem Statement
Many LLM chat applications suffer from clunky user interactions, including blocking latency where users must wait for entire responses to generate before seeing any feedback. Additionally, managing conversational context across stateless HTTP interactions presents challenges. This project aims to address these issues by delivering a responsive web interface that streams model outputs token-by-token while accurately maintaining conversation history and session states.

## 3. Key Requirements
- **Streamlit Chat Interface**: Modern UI utilizing Streamlit native chat elements (`st.chat_message`, `st.chat_input`) to provide a clean, user-friendly conversational experience.
- **Streaming Token Output**: Real-time streaming response generation to reduce perceived latency and enhance user engagement.
- **Chat Message History**: Complete tracking and rendering of previous user queries and assistant responses throughout the conversation.
- **Session State Management**: Robust handling of conversation history and configuration parameters across Streamlit re-renders using `st.session_state`.

## 4. Technologies
- **Python**: Core programming language.
- **Streamlit**: Web application framework for the user interface and state management.
- **LangChain**: Framework for LLM integration, prompt templates, and streaming response callbacks/handlers.

## 5. Suggested Project Workflow
1. **Environment Setup**: Set up virtual environment and configure required API keys.
2. **UI & Session Initialization**: Initialize Streamlit layout and setup `st.session_state` to persist message histories across runs.
3. **LangChain & LLM Integration**: Configure the LangChain chat model with streaming callback support.
4. **Input & Response Handling**: Capture user inputs via `st.chat_input`, display the query, and trigger streaming responses.
5. **Testing & Evaluation**: Validate context retention, conversational flow, edge cases (e.g. empty messages, session reset), and UI responsiveness.

## 6. Installation and Execution Instructions *(To Be Finalized)*
> **Note:** The following instructions are provisional and will be finalized once implementation dependencies are established.

### Prerequisites
- Python 3.9+ installed
- Virtual environment tool (`venv` or `conda`)

### Provisional Setup
```bash
# Navigate to the project directory
cd Task-04-Streamlit-Chatbot

# Create and activate virtual environment (provisional)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies (to be finalized)
pip install -r requirements.txt

# Run the Streamlit application (to be finalized)
streamlit run app.py
```
