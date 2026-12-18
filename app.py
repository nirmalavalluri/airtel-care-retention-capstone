"""Part E4: the care console. Runs locally and offline:  streamlit run app.py
Every question passes the input guard first; allowed questions are answered with the retrieval configuration
selected in outputs/rag_choice.json. No key, no network, no public address."""
import time

import streamlit as st

from guards import RateLimiter, guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store, load_choice


@st.cache_resource
def get_store():
    """Build the chunk store and read the chosen configuration once per server process."""
    choice = load_choice()
    return build_store(choice["strategy"]), choice


st.title("Airtel Care Desk Assistant (offline demo)")
st.caption("Answers come only from the fictional help-centre articles. Synthetic data, stand-in models.")

if "history" not in st.session_state:
    st.session_state.history = []
if "limiter" not in st.session_state:
    st.session_state.limiter = RateLimiter(max_calls=10, window_seconds=60)

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision == "allow" and not st.session_state.limiter.allow(time.time()):
        decision = "rate_limited"
    if decision != "allow":
        st.warning("Blocked: %s" % decision)
        outcome = "blocked: %s" % decision
    else:
        store, choice = get_store()
        reply = answer(store, question, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "refused"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### History")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n*%s*" % (item["question"], item["outcome"]))
    st.sidebar.divider()
