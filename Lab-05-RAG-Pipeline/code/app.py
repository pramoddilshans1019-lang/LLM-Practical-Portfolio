"""Step 3 + Task: Streamlit chat app. Users can upload several PDFs at any time and ask questions about them.

Run with:  streamlit run app.py
"""
import os
import time
import streamlit as st
from rag_core import DOCS_DIR, get_vectorstore, get_llm, add_pdf, indexed_sources, answer

st.set_page_config(page_title="University AI Assistant", page_icon="🎓")
os.makedirs(DOCS_DIR, exist_ok=True)


@st.cache_resource
def load_resources():
    return get_vectorstore(), get_llm()


vs, llm = load_resources()

# ---------- Sidebar: upload and manage documents ----------
with st.sidebar:
    st.header("📄 Documents")
    uploaded = st.file_uploader("Upload one or more PDFs", type="pdf", accept_multiple_files=True)
    if uploaded and st.button("Add to knowledge base", type="primary"):
        for f in uploaded:
            path = os.path.join(DOCS_DIR, f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            with st.spinner(f"Indexing {f.name}..."):
                t0 = time.time()
                pages, chunks = add_pdf(vs, path)
            if pages == 0:
                st.warning(f"{f.name}: no text found (scanned PDF?)")
            else:
                st.success(f"{f.name}: {pages} pages → {chunks} chunks ({time.time() - t0:.1f}s)")

    sources = indexed_sources(vs)
    st.subheader("Indexed documents")
    if sources:
        for s in sources:
            st.write("•", s)
        selected = st.multiselect("Search only these documents (optional)", sources)
    else:
        st.info("No documents yet. Upload a PDF to start.")
        selected = []

    k = st.slider("Chunks to retrieve (top-k)", 1, 10, 4)
    if st.button("Clear chat"):
        st.session_state.messages = []

# ---------- Chat ----------
st.title("🎓 University AI Assistant")
st.caption("Ask questions based on the uploaded university documents")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                st.markdown(m["sources"])

question = st.chat_input("Ask your university question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            t0 = time.time()
            reply, docs = answer(vs, llm, question, k=k, sources=selected or None)
            elapsed = time.time() - t0
        st.markdown(reply)
        src_md = "\n".join(f"- **{d.metadata['source']}**, page {d.metadata['page']}: "
                           f"_{d.page_content[:150].strip()}..._" for d in docs)
        if docs:
            src_md += f"\n\n⏱ {elapsed:.1f}s"
            with st.expander("Sources"):
                st.markdown(src_md)
    st.session_state.messages.append({"role": "assistant", "content": reply, "sources": src_md})
