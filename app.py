
import streamlit as st

from rag_pipeline import initialize_rag, ask_question


# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="Axis Bank AI Assistant",
    page_icon="🏦",
    layout="wide"
)


# --------------------------------
# Custom CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f7f9fc;
}

.main-title {
    font-size: 30px;
    font-weight: 700;
    color: #97144D;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
}

.stChatMessage {
    border-radius: 12px;
}

[data-testid="stSidebar"] {
    background-color: #ffffff;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# Initialize RAG
# --------------------------------

@st.cache_resource
def load_rag():
    return initialize_rag()


with st.spinner("Initializing Axis Bank AI Assistant..."):
    rag_chain = load_rag()


# --------------------------------
# Session state
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------
# Sidebar
# --------------------------------

with st.sidebar:

    st.markdown("## 🏦 Axis Bank AI")

    st.caption("Credit Card Information Assistant")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.markdown("### Suggested Questions")

    suggestions = [
        "What are the types of cards available?",
        "What are the annual fees?",
        "What are the late payment charges?",
        "What are the cash withdrawal charges?",
        "What are the interest rates?"
    ]

    for question in suggestions:

        if st.button(question, use_container_width=True):

            st.session_state.pending_question = question

    st.divider()

    st.caption("Powered by RAG + FAISS + Groq")


# --------------------------------
# Main Chat Interface
# --------------------------------

st.markdown(
    '<div class="main-title">Axis Bank AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask questions about Axis Bank Credit Card terms and conditions.</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------
# Welcome message
# --------------------------------

if not st.session_state.messages:

    st.markdown("### 👋 Hello! How can I help you?")

    st.write(
        "I can help you understand Axis Bank credit card fees, "
        "charges, payment rules and other MITC information."
    )


# --------------------------------
# Display chat history
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if "status" in message:

                st.caption(
                    f"Status: {message['status']}"
                )

            if "sources" in message:

                with st.expander("View Sources"):

                    st.write(message["sources"])


# --------------------------------
# User input
# --------------------------------

prompt = st.chat_input("Ask anything about Axis Bank credit cards...")

if "pending_question" in st.session_state:

    prompt = st.session_state.pop("pending_question")


# --------------------------------
# Generate response
# --------------------------------

if prompt:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Searching MITC documents..."):

            try:

                response = ask_question(
                    rag_chain,
                    prompt
                )

                answer = response["answer"]
                status = response["status"]
                sources = response["sources"]

                st.markdown(answer)

                st.caption(f"Status: {status}")

                with st.expander("View Sources"):
                    st.write(sources)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "status": status,
                    "sources": sources
                })

            except Exception as e:

                st.error(f"Something went wrong: {e}")


