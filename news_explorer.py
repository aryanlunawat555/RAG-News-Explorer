
"""
news_explorer.py

A single-file News Explorer:
- Scrapes news from RSS feeds (and optionally NewsAPI)
- Ingests articles into Chroma vector DB using embeddings (OpenAI/Google/HF)
- Provides RAG retrieval and answers via an LLM (OpenAI or Google Gemini)
- Exposes a Streamlit UI with: ingest now, ask question, view articles
- Includes a simple LangChain Agent with a 'search_news' tool that the agent can call

Usage:
    streamlit run news_explorer.py
"""

from dotenv import load_dotenv
load_dotenv()

import os
import time
import json
from typing import List, Optional
from dataclasses import dataclass

import feedparser
from newspaper import Article
from datetime import datetime, timezone

from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document

# Vector store and embeddings
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.embeddings import HuggingFaceEmbeddings

# LLMs & chains
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI

# LangChain Google adapter (optional)
try:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    _HAS_GOOGLE_GENAI = True
except Exception:
    _HAS_GOOGLE_GENAI = False

# Tools & agents
from langchain.agents import initialize_agent, Tool
from langchain import OpenAI  # lighter alias if needed

# Streamlit UI
import streamlit as st

# ----------------------
# Configuration & Utils
# ----------------------

CHROMA_PERSIST_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)

# Default RSS feeds (mix of international). Add/remove feeds as needed.
DEFAULT_RSS_FEEDS = [
    "http://feeds.reuters.com/reuters/topNews",
    "http://feeds.bbci.co.uk/news/rss.xml",
    "https://rss.cnn.com/rss/edition.rss",
    "https://www.aljazeera.com/xml/rss/all.xml",
    # add regional/other feeds
]

# Simple Article data container
@dataclass
class ArticleMeta:
    id: str
    title: str
    url: str
    published: Optional[str]
    source: str
    text: str

# ----------------------
# Scraping/insertion code
# ----------------------

def fetch_rss_articles(rss_urls: List[str], max_articles_per_feed: int = 8) -> List[ArticleMeta]:
    """Fetch latest entries from RSS feeds and download full article text via newspaper3k."""
    out = []
    for feed in rss_urls:
        try:
            parsed = feedparser.parse(feed)
            entries = parsed.entries[:max_articles_per_feed]
            for e in entries:
                # attempt to get full article text via newspaper
                url = e.get("link") or e.get("id")
                title = e.get("title", "")[:250]
                published = e.get("published", e.get("updated", None))
                source = parsed.feed.get("title", feed)
                # fetch article content with newspaper3k (robust)
                text = ""
                try:
                    art = Article(url)
                    art.download()
                    art.parse()
                    text = art.text
                except Exception:
                    # fallback to RSS summary
                    text = e.get("summary", "") or (e.get("description", "") if e.get("description") else "")
                if text and len(text.strip()) > 50:
                    aid = f"{source}-{hash(url)}"
                    out.append(ArticleMeta(id=aid, title=title, url=url, published=published, source=source, text=text))
        except Exception as exc:
            print(f"Error fetching feed {feed}: {exc}")
    # deduplicate by url/title coarse
    unique = {}
    for a in out:
        unique[a.url] = a
    return list(unique.values())

# Optional: fetch from NewsAPI if provided (requires NEWSAPI_KEY)
def fetch_newsapi_articles(api_key: str, query: Optional[str] = None, page_size: int = 20) -> List[ArticleMeta]:
    import requests
    url = "https://newsapi.org/v2/top-headlines"
    params = {"apiKey": api_key, "pageSize": page_size, "language": "en"}
    if query:
        params["q"] = query
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    out = []
    for art in data.get("articles", []):
        body = art.get("content") or art.get("description") or ""
        title = art.get("title", "")[:250]
        url = art.get("url")
        src = art.get("source", {}).get("name", "NewsAPI")
        published = art.get("publishedAt")
        if url and body:
            aid = f"{src}-{hash(url)}"
            out.append(ArticleMeta(id=aid, title=title, url=url, published=published, source=src, text=body))
    return out

# ----------------------
# Embeddings + Vector DB
# ----------------------

def get_embeddings_model():
    """
    Prefer OpenAI embeddings if OPENAI_API_KEY present.
    Else prefer Google Generative embeddings if GOOGLE_API_KEY present and package installed.
    Else fallback to HuggingFaceSentenceTransformers (local).
    """
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIEmbeddings()  # default model selection by langchain
    if _HAS_GOOGLE_GENAI and os.getenv("GOOGLE_API_KEY"):
        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    # fallback
    # Using sentence-transformers model name 'all-MiniLM-L6-v2' (small & fast)
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_llm():
    """Return a Chat LLM wrapper. Prefers OpenAI then Google; set temperature as needed."""
    if os.getenv("OPENAI_API_KEY"):
        # you can set model_name to "gpt-4o-mini" etc based on your access
        return ChatOpenAI(temperature=0, model_name="gpt-4o-mini")  # change model if you want
    if _HAS_GOOGLE_GENAI and os.getenv("GOOGLE_API_KEY"):
        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)
    # final fallback: OpenAI (if nothing set this will error) - keep as explicit
    raise RuntimeError("No LLM API key detected. Set OPENAI_API_KEY or GOOGLE_API_KEY.")

def get_or_create_vectordb(persist_directory: str = CHROMA_PERSIST_DIR, embeddings=None):
    """Load or create a Chroma vector DB with persistence."""
    if embeddings is None:
        embeddings = get_embeddings_model()
    # Chroma will create the directory automatically when persistence is enabled
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    return vectordb

def ingest_articles_to_chroma(articles: List[ArticleMeta], persist_directory: str = CHROMA_PERSIST_DIR, chunk_size=1000, chunk_overlap=150):
    """Split article text and upsert into Chroma vectorstore. Returns number inserted."""
    if not articles:
        return 0
    embeddings = get_embeddings_model()
    vectordb = get_or_create_vectordb(persist_directory=persist_directory, embeddings=embeddings)
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    texts = []
    metadatas = []
    ids = []
    for art in articles:
        splits = text_splitter.split_text(art.text)
        for i, s in enumerate(splits):
            # create a document id per chunk
            chunk_id = f"{art.id}-chunk-{i}"
            ids.append(chunk_id)
            texts.append(s)
            metadatas.append({
                "title": art.title,
                "url": art.url,
                "source": art.source,
                "published": art.published,
            })
    # use add_texts/upsert (Chroma via LangChain)
    vectordb.add_texts(texts=texts, metadatas=metadatas, ids=ids)
    vectordb.persist()
    return len(texts)

# ----------------------
# Retrieval & QA
# ----------------------

def build_retriever(k: int = 4, persist_directory: str = CHROMA_PERSIST_DIR):
    embeddings = get_embeddings_model()
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    return retriever

def run_retrieval_qa(question: str, retriever, llm, chain_type="map_reduce", return_sources: bool = True):
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type=chain_type, retriever=retriever, return_source_documents=return_sources)
    result = qa.run(question)
    return result

# ----------------------
# Lightweight Agent (LangChain tools)
# ----------------------

def build_agent_with_retriever(llm, retriever):
    """
    Create LangChain tools:
    - search_news: returns short concatenated snippets from the retriever
    - get_article_list: returns titles of recent articles (useful to agent)
    Then initialize a zero-shot agent that can call those tools.
    """
    def search_news_tool(query: str) -> str:
        docs = retriever.get_relevant_documents(query)
        # return short combined snippets with metadata for sources
        out = []
        for d in docs[:8]:
            md = d.metadata or {}
            title = md.get("title", "")[:120]
            url = md.get("url", "")
            excerpt = d.page_content[:400].replace("\n", " ").strip()
            published = md.get("published")
            out.append(f"TITLE: {title}\nPUBLISHED: {published}\nURL: {url}\nEXCERPT: {excerpt}\n---")
        return "\n".join(out) or "No matching articles found."

    def list_titles_tool(_: str) -> str:
        docs = retriever.get_relevant_documents(" ")  # retrieve latest by vector ordering
        titles = [f"- {d.metadata.get('title','(no title)')} ({d.metadata.get('source')})" for d in docs[:20]]
        return "\n".join(titles) if titles else "No articles in DB."

    tools = [
        Tool(name="search_news", func=search_news_tool, description="Search news store for relevant article excerpts; input is a query string."),
        Tool(name="list_titles", func=list_titles_tool, description="List recent article titles in the local news DB; input is ignored."),
    ]

    agent = initialize_agent(tools, llm, agent="zero-shot-react-description", verbose=False)
    return agent

# ----------------------
# Streamlit App
# ----------------------

st.set_page_config(page_title="News Explorer — RAG + Agent", layout="wide")
st.title("📰 News Explorer — Personal News Analyst (RAG + Agent)")

# Sidebar: configuration & ingestion controls
st.sidebar.header("Ingest / Config")
rss_input = st.sidebar.text_area("RSS feeds (one per line)", value="\n".join(DEFAULT_RSS_FEEDS), height=180)
use_newsapi = st.sidebar.checkbox("Use NewsAPI (if NEWSAPI_KEY set)", value=False)
newsapi_key_env = os.getenv("NEWSAPI_KEY", "")

k_retriever = st.sidebar.slider("Retriever k (results)", min_value=1, max_value=10, value=4)
model_choice = st.sidebar.selectbox("LLM provider (detected)", options=["auto-detect", "OpenAI (requires OPENAI_API_KEY)", "Google Gemini (requires GOOGLE_API_KEY)"])

# Buttons
if st.sidebar.button("Fetch & Ingest Now"):
    with st.spinner("Fetching RSS and ingesting to Chroma..."):
        rss_list = [line.strip() for line in rss_input.splitlines() if line.strip()]
        articles = fetch_rss_articles(rss_list, max_articles_per_feed=6)
        # optionally include NewsAPI
        if use_newsapi and newsapi_key_env:
            try:
                na = fetch_newsapi_articles(newsapi_key_env, page_size=20)
                articles.extend(na)
            except Exception as e:
                st.sidebar.error(f"NewsAPI fetch failed: {e}")
        n_inserted = ingest_articles_to_chroma(articles)
        st.sidebar.success(f"Ingested {n_inserted} chunks from {len(articles)} articles into Chroma.")

# Show DB stats (approx)
try:
    retriever = build_retriever(k=k_retriever)
    # attempt to show count (chroma has get method)
    chroma_db = retriever.vectorstore
    try:
        count = chroma_db._collection.count() if hasattr(chroma_db._collection, "count") else None
    except Exception:
        count = None
    st.sidebar.markdown(f"**Chroma dir:** `{CHROMA_PERSIST_DIR}`")
    st.sidebar.markdown(f"**Indexed chunks (approx):** {count if count is not None else 'unknown'}")
except Exception as exc:
    st.sidebar.warning("Chroma DB not found yet. Ingest data to create DB.")

# Main UI: Query box
st.subheader("Ask the news analyst")
question = st.text_input("Ask about current news (e.g., 'What's happening with AI regulation in the EU?')")

col1, col2 = st.columns([2,1])

with col1:
    if st.button("Get Answer") and question:
        try:
            with st.spinner("Running retrieval + LLM..."):
                llm = get_llm()
                retriever = build_retriever(k=k_retriever)
                qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="map_reduce", retriever=retriever, return_source_documents=True)
                out = qa_chain(question)
                answer = out['result'] if isinstance(out, dict) and 'result' in out else out
                st.markdown("### Answer")
                st.write(answer)
                # show sources
                if isinstance(out, dict) and out.get("source_documents"):
                    st.markdown("#### Source excerpts")
                    for d in out["source_documents"][:6]:
                        md = d.metadata or {}
                        st.write(f"**{md.get('title','(no title)')}** — {md.get('source')} — {md.get('published')}")
                        st.write(d.page_content[:600] + ("..." if len(d.page_content) > 600 else ""))
                        st.write(f"URL: {md.get('url')}")
                        st.write("---")
                else:
                    st.info("No source documents returned by chain.")
        except Exception as e:
            st.error(f"Error: {e}")

with col2:
    st.markdown("### Agent tools")
    st.write("Use the agent (it can call internal tools like search_news and list_titles).")
    agent_query = st.text_input("Agent: Ask to perform multi-step tasks (e.g., 'Summarize the latest EU tech regulation stories')", key="agent_query")
    if st.button("Run Agent") and agent_query:
        try:
            with st.spinner("Agent thinking..."):
                llm = get_llm()
                retriever = build_retriever(k=k_retriever)
                agent = build_agent_with_retriever(llm, retriever)
                agent_response = agent.run(agent_query)
                st.markdown("#### Agent response")
                st.write(agent_response)
        except Exception as e:
            st.error(f"Agent error: {e}")

st.markdown("---")
st.subheader("Inspect articles in the DB")
inspect_q = st.text_input("Filter by keyword (title/source) or leave empty to show recent (max 30)", key="inspect")
if st.button("Show articles"):
    try:
        retriever = build_retriever(k=30)
        docs = retriever.get_relevant_documents(inspect_q or " ")
        st.write(f"Showing up to {len(docs[:30])} chunks (titles may repeat across chunks).")
        for d in docs[:30]:
            md = d.metadata or {}
            st.write(f"**{md.get('title','(no title)')}** — {md.get('source')} — {md.get('published')}")
            st.write(d.page_content[:320] + ("..." if len(d.page_content) > 320 else ""))
            st.write(f"URL: {md.get('url')}")
            st.write("---")
    except Exception as e:
        st.error(f"Inspect error: {e}")

# Footer: tips and run instructions
st.markdown("---")
st.write("**Tips:**")
st.write("- Use the left sidebar to add feeds and ingest. Run ingestion once per day (cron / scheduler).")
st.write("- If you have an OpenAI or Google API key set, the app will use that LLM and embeddings automatically.")
st.write("- To schedule ingestion, run this script's ingestion logic from a cronjob or serverless function; the Streamlit app is interactive only.")
