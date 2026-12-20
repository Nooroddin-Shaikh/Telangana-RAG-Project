import streamlit as st
from dotenv import load_dotenv
from src.rag_pipeline import build_rag_chain, load_vectorstore

load_dotenv()
st.set_page_config(page_title="Invest Telangana RAG", page_icon="📊", layout="wide")
st.title("📊 Invest Telangana Global Summit 2026")
st.caption("Ask questions about the official summit report. Answers are grounded in the indexed PDF.")

@st.cache_resource(show_spinner="Loading search index and language model...")
def get_chain():
    store = load_vectorstore()
    return build_rag_chain(store)

try:
    chain = get_chain()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Run `python -m src.ingest` first to create the search index.")
    st.stop()
except Exception as exc:
    st.error(f"Application initialization failed: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("About")
    st.write("This app uses hybrid retrieval: NumPy semantic search + BM25 keyword search.")
    st.write("The report is split into fixed-size chunks during ingestion.")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for source in message["sources"]:
                    st.write(f"Page {source['page']}: {source['preview']}")

question = st.chat_input("Ask something about the summit report...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the report and preparing an answer..."):
            try:
                result = chain({"question": question})
                answer = result["answer"]
                sources = result["sources"]
                st.markdown(answer)
                if sources:
                    with st.expander("Retrieved sources"):
                        for source in sources:
                            st.write(f"Page {source['page']}: {source['preview']}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as exc:
                st.error(f"Could not answer this question: {exc}")
