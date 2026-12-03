from pathlib import Path
import streamlit as st
from rag_engine import RAGEngine
from guardrails import check_request
from token_tracker import log_usage

st.set_page_config(page_title="ECE Grounded Study Assistant", page_icon="📘")
st.title("ECE Grounded Study Assistant")
st.caption("Answers are grounded in uploaded ECE documents. Sources are shown below.")

@st.cache_resource
def load_engine():
    return RAGEngine()

engine = load_engine()
DATA = Path("data")
DATA.mkdir(exist_ok=True)

with st.sidebar:
    st.header("1. Upload ECE documents")
    uploads = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Process documents", type="primary"):
        if not uploads:
            st.warning("Upload at least one document.")
        else:
            paths = []
            for f in uploads:
                p = DATA / Path(f.name).name
                p.write_bytes(f.getbuffer())
                paths.append(p)
            count = engine.build_index(paths)
            st.success(f"Indexed {count} chunks from {len(paths)} file(s).")

st.subheader("2. Ask an ECE question")
question = st.text_input("Example: What does a MOSFET do?")
if st.button("Ask assistant"):
    allowed, message, reason = check_request(question)
    if not allowed:
        st.warning(message)
        st.caption(f"Guardrail category: {reason}")
    elif not engine.is_ready:
        st.error("Please upload and process your ECE documents first.")
    else:
        result = engine.ask(question)
        usage = log_usage(question, engine, result)
        if not result["found"]:
            st.info(result["answer"])
        else:
            st.markdown("### Answer from your documents")
            st.write(result["answer"])
            st.markdown("### Retrieved passages and sources")
            for i, p in enumerate(result["passages"], 1):
                with st.expander(f"{i}. {p['source']} | Chunk {p['chunk_id']} | Similarity {p['score']:.3f}", expanded=(i == 1)):
                    st.write(p["text"])
        st.markdown("### Usage measurement")
        st.write(f"Estimated tokens processed: **{usage['total_tokens']}**")
        st.caption("Estimated token count covers the question and retrieved context. Local embedding inference uses no paid LLM API, so API cost is $0.00; device/compute cost is not measured.")

st.divider()
st.caption("Scope: ECE study assistance only. Answers are limited to the indexed documents.")
