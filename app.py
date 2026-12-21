"""SchemeSathi: ask about a government scheme in Hindi or English, get an answer with the page it came from.

Run:  streamlit run app.py
"""

import os

import streamlit as st

try:
    for _key in ("GROQ_API_KEY", "OPENROUTER_API_KEY"):
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

from scheme import answer, load_corpus  # noqa: E402

st.set_page_config(page_title="SchemeSathi", page_icon="🌾", layout="centered")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 780px;}
      .src {font-size: .85rem; opacity: .75;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("SchemeSathi")
st.caption(
    "Government scheme documents are written in English and buried in PDFs. "
    "Ask in Hindi or English, get an answer with the page it came from."
)


@st.cache_data(show_spinner=False)
def corpus():
    return load_corpus()


try:
    chunks = corpus()
except Exception as error:
    st.error(f"Could not read the documents in data/: {error}")
    st.stop()

st.caption(f"{len(chunks)} passages from {len(set(c['source'] for c in chunks))} official documents")

question = st.text_input("Your question / अपना सवाल", placeholder="Who is eligible for PM-KISAN?")

examples = [
    "Who is eligible for PM-KISAN?",
    "पीएम किसान के लिए कौन पात्र है?",
    "What documents are needed to apply?",
]
cols = st.columns(len(examples))
for col, example in zip(cols, examples):
    if col.button(example, use_container_width=True):
        question = example

if st.button("Ask", type="primary") or question in examples:
    if not question.strip():
        st.warning("Type a question first.")
    else:
        with st.spinner("Searching the documents..."):
            try:
                text, sources, search_query = answer(question, chunks)
            except Exception as error:
                st.error(str(error))
                text = None

        if text:
            st.markdown(text)
            if sources:
                with st.expander("Where this came from"):
                    for source in sources:
                        st.markdown(
                            f'<div class="src">[{source["n"]}] {source["source"]}, page {source["page"]}</div>',
                            unsafe_allow_html=True,
                        )
                    if search_query and search_query.strip() != question.strip():
                        st.markdown(
                            f'<div class="src">Searched the English documents for: {search_query}</div>',
                            unsafe_allow_html=True,
                        )

st.divider()
st.caption(
    "Answers come only from the documents in data/. If the answer is not in them, it says so."
)
