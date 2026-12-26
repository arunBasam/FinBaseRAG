"""Streamlit chat interface. Run with: streamlit run app.py"""
import logging

import streamlit as st

from answer import Assistant

st.set_page_config(page_title="FinBase Support", page_icon="💬")


@st.cache_resource(show_spinner="Loading the knowledge base…")
def load_assistant():
    return Assistant()  # built once, shared by all visitors


def show(result):
    st.markdown(result["answer"])
    for s in result["sources"]:
        with st.expander(f"[{s['n']}] {s['doc']} · Section {s['section']} · page {s['page']}"):
            st.text(s["text"])


assistant = load_assistant()
turns = st.session_state.setdefault("turns", [])  # one list per visitor

st.title("FinBase Support Assistant")
st.caption("Answers come from FinBase policy documents. Check important details with support.")
if st.sidebar.button("New conversation"):
    turns.clear()

for question, result in turns:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        show(result)

if question := st.chat_input("Ask about loans, cards, UPI, deposits or KYC"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents…"):
                history = [(q, r["answer"]) for q, r in turns]
                result = assistant.ask(question, history)
        except Exception:
            logging.exception("Could not answer")
            st.error("Something went wrong. Please try again in a minute.")
        else:
            show(result)
            turns.append((question, result))