
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import hash_embed, mock_answer, FALLBACK, REFUSAL
from rag import SYSTEM_PROMPT


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


st.set_page_config(page_title="Airtel Care Desk", page_icon="📞")

st.title("Airtel Customer Care Desk")


@st.cache_resource
def load_chunk_store():
    """Load knowledge-base articles and create article chunks once."""

    articles = pd.read_csv(DATA / "kb_articles.csv")

    chunks = []

    for _, row in articles.iterrows():
        chunks.append({
            "article_id": str(row["article_id"]),
            "text": str(row["text"])
        })

    vectors = np.array([
        hash_embed(chunk["text"]) for chunk in chunks
    ])

    return chunks, vectors


def get_answer(question):
    """Retrieve facts and generate an answer using the selected RAG setup."""

    with open(OUTPUTS / "rag_choice.json", "r", encoding="utf-8") as f:
        choice = json.load(f)

    chunks, vectors = load_chunk_store()

    question_vector = hash_embed(question)

    similarities = vectors @ question_vector

    # Stable ranking: preserve original order when scores are tied.
    ranked_indices = sorted(
        range(len(chunks)),
        key=lambda i: (-similarities[i], i)
    )

    top_index = ranked_indices[0]
    threshold = float(choice["threshold"])
    k = int(choice["k"])

    if similarities[top_index] < threshold:
        return FALLBACK

    selected_chunks = [
        chunks[i]["text"]
        for i in ranked_indices[:k]
    ]

    prompt = (
        SYSTEM_PROMPT
        + "\nFACTS:\n"
        + "\n".join(selected_chunks)
        + "\nQUESTION: "
        + question
    )

    return mock_answer(prompt)


if "history" not in st.session_state:
    st.session_state.history = []


question = st.text_input(
    "Ask the care desk",
    key="question"
)

if st.button("Ask", key="ask"):

    decision = guard(question)

    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)

    else:
        answer = get_answer(question)

        if answer == FALLBACK or answer == REFUSAL:
            outcome = answer
            st.error(answer)
        else:
            outcome = answer
            st.success(answer)

    st.session_state.history.append({
        "question": question,
        "outcome": outcome
    })


st.sidebar.title("Question History")

for item in st.session_state.history:
    st.sidebar.markdown("**Question:** " + item["question"])
    st.sidebar.markdown("**Outcome:** " + item["outcome"])
    st.sidebar.divider()
