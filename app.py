import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import OpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores.chroma import Chroma

load_dotenv()

st.set_page_config(page_title="HW4 News Analyzer", page_icon="📰")
st.title("HW4: News Research Assistant 📰")

INDEX_DIR = "chroma_index_hw4"

if "index_ready" not in st.session_state:
    st.session_state["index_ready"] = os.path.exists(INDEX_DIR)

llm = OpenAI(temperature=0.9, max_tokens=500)

def build_index_from_urls(url_list, index_path):
    status = st.empty()
    status.info("Fetching article content... ⏳")
    loader = UnstructuredURLLoader(urls=url_list)
    docs = loader.load()

    status.info("Splitting text into chunks... ✂️")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", ","],
        chunk_size=1000,
        chunk_overlap=100
    )
    chunked_docs = splitter.split_documents(docs)

    status.info("Generating embeddings and saving index... ⚙️")
    embed_model = OpenAIEmbeddings()

    Chroma.from_documents(
        documents=chunked_docs,
        embedding=embed_model,
        persist_directory=index_path
    )

    status.success("Index successfully built! 🎉")
    st.session_state["index_ready"] = True


def load_index(index_path):
    embed_model = OpenAIEmbeddings()
    return Chroma(
        embedding_function=embed_model,
        persist_directory=index_path
    )


def run_qa(query, index_path):
    vectorstore = load_index(index_path)
    retriever = vectorstore.as_retriever()

    docs = retriever.get_relevant_documents(query)

    if not docs:
        return {"answer": "I couldn't find relevant information in the indexed articles.", "sources": ""}

    context = "\n\n".join(d.page_content for d in docs)
    prompt = (
        "You are a helpful assistant answering questions about news articles.\n\n"
        "Use ONLY the information in the context below to answer the question.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer clearly and concisely:"
    )

    answer = llm(prompt)

    source_set = set()
    for d in docs:
        src = d.metadata.get("source", "").strip()
        if src:
            source_set.add(src)
    sources = "\n".join(sorted(source_set))

    return {"answer": answer, "sources": sources}


st.sidebar.header("Step 1: Enter News URLs")
input_urls = []
for i in range(3):
    u = st.sidebar.text_input(f"Article URL {i + 1}")
    if u.strip():
        input_urls.append(u.strip())

process_btn = st.sidebar.button("Create Index")

if process_btn:
    if not input_urls:
        st.sidebar.error("Please enter at least one URL.")
    else:
        build_index_from_urls(input_urls, INDEX_DIR)

st.subheader("Step 2: Ask questions about the articles")

user_question = st.text_input(
    "Ask a question:",
    placeholder="Example: What are the key claims made in the articles?"
)

if user_question:
    if not st.session_state["index_ready"]:
        st.error("No index found. Please process URLs in the sidebar first.")
    else:
        with st.spinner("Analyzing articles..."):
            result = run_qa(user_question, INDEX_DIR)

        st.subheader("Answer")
        st.write(result.get("answer", "No answer returned."))

        sources = result.get("sources", "")
        if sources:
            st.subheader("Sources")
            for src in sources.split("\n"):
                if src.strip():
                    st.write(f"- {src.strip()}")
