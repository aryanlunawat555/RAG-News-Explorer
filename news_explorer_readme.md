# 📰 News Explorer — Personal News Analyst (RAG + Agent)

A comprehensive news analysis tool that combines RSS feed scraping, vector database storage, and AI-powered question answering using Retrieval-Augmented Generation (RAG) and LangChain agents.

## ✨ Features

- **Multi-source News Ingestion**: Scrapes from RSS feeds and optionally NewsAPI
- **Vector Database Storage**: Uses Chroma DB with embeddings for semantic search
- **AI-Powered Q&A**: Ask questions about current news using OpenAI or Google Gemini
- **LangChain Agent**: Intelligent agent with custom tools for complex news analysis
- **Interactive Web UI**: Clean Streamlit interface for easy interaction
- **Flexible LLM Support**: Works with OpenAI GPT models or Google Gemini

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download

Save the `news_explorer.py` file to your desired directory.

### Step 2: Install Dependencies

Run the following commands in your terminal:

```bash
# Upgrade pip
pip install --upgrade pip

# Install all required packages
pip install langchain chromadb streamlit PyPDF2 feedparser newspaper3k tiktoken \
            langchain-google-genai openai sentence-transformers python-dotenv

# Install additional dependency for newspaper3k
pip install lxml_html_clean
```

### Step 3: Create Environment File

Create a `.env` file in the same directory as `news_explorer.py` with the following content:

```properties
# Google Gemini API Key (Primary LLM)
GOOGLE_API_KEY=your_actual_gemini_api_key_here

# Chroma Database Directory
CHROMA_DIR=./chroma_db

# Optional: NewsAPI Key (for additional news sources)
NEWSAPI_KEY=

# Optional: OpenAI API Key (alternative LLM)
OPENAI_API_KEY=
```

## 🔑 API Key Setup

### Getting a Google Gemini API Key

1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Click "Create API Key"
4. Copy the generated API key
5. Replace `your_actual_gemini_api_key_here` in your `.env` file

### Optional: NewsAPI Key

1. Visit [NewsAPI](https://newsapi.org/)
2. Sign up for a free account
3. Copy your API key from the dashboard
4. Add it to the `NEWSAPI_KEY` field in `.env`

### Optional: OpenAI API Key

1. Go to [OpenAI Platform](https://platform.openai.com/api-keys)
2. Create an account and add billing information
3. Generate an API key
4. Add it to the `OPENAI_API_KEY` field in `.env`

## 🚀 Usage

### Start the Application

```bash
streamlit run news_explorer.py
```

**Alternative command** (if the above doesn't work):
```bash
python -m streamlit run news_explorer.py
```

The application will open in your web browser at `http://localhost:8501`

### First Time Setup

1. **Ingest News Data**: Click "Fetch & Ingest Now" in the sidebar to populate your database
2. **Configure RSS Feeds**: Edit the RSS feed list in the sidebar to add your preferred news sources
3. **Ask Questions**: Use the main query box to ask about current news

### Example Queries

- "What's happening with AI regulation in the EU?"
- "Summarize recent developments in climate change policy"
- "What are the latest tech industry layoffs?"
- "Tell me about recent economic indicators"

## 📁 Project Structure

```
your-project-directory/
├── news_explorer.py          # Main application file
├── .env                      # Environment variables (API keys)
├── chroma_db/               # Vector database (created automatically)
└── README.md                # This file
```

## ⚙️ Configuration Options

### RSS Feeds

Default feeds include:
- Reuters Top News
- BBC News
- CNN Edition
- Al Jazeera

You can add more feeds in the sidebar or modify the `DEFAULT_RSS_FEEDS` list in the code.

### LLM Priority

The application automatically detects and uses LLMs in this order:
1. OpenAI (if `OPENAI_API_KEY` is set)
2. Google Gemini (if `GOOGLE_API_KEY` is set)
3. Fallback to HuggingFace embeddings (local, no API key required)

### Database Settings

- **Chroma Directory**: Configurable via `CHROMA_DIR` in `.env`
- **Chunk Size**: Default 1000 characters with 150 character overlap
- **Retrieval Count**: Adjustable in the sidebar (1-10 results)

## 🔧 Troubleshooting

### Common Issues

**"No LLM API key detected" Error**
- Ensure your `.env` file is in the same directory as `news_explorer.py`
- Verify your API key is correctly formatted in the `.env` file
- Check that `python-dotenv` is installed

**RSS Feed Errors**
- Some feeds may be temporarily unavailable
- Try removing problematic feeds and adding alternatives
- Check your internet connection

**Empty Database**
- Run "Fetch & Ingest Now" to populate the database
- Wait for the ingestion process to complete
- Check that RSS feeds are accessible

**Streamlit Not Found**
- Ensure streamlit is installed: `pip install streamlit`
- Try using `python -m streamlit run news_explorer.py`

### Performance Tips

- Ingest news data once per day to keep it fresh
- Use 4-6 RSS feeds for optimal performance
- Adjust chunk size based on your use case

## 📝 Advanced Usage

### Scheduled Ingestion

For automated news updates, you can run the ingestion logic separately:

```python
from news_explorer import fetch_rss_articles, ingest_articles_to_chroma, DEFAULT_RSS_FEEDS

# Fetch and ingest articles
articles = fetch_rss_articles(DEFAULT_RSS_FEEDS)
ingest_articles_to_chroma(articles)
```

### Custom RSS Feeds

Add specialized feeds for your interests:

```python
CUSTOM_FEEDS = [
    "https://feeds.feedburner.com/TechCrunch",
    "https://www.wired.com/feed",
    "https://rss.cbc.ca/lineup/topstories.xml"
]
```

## 📄 License

This project is provided as-is for educational and personal use.

## 🤝 Contributing

Feel free to submit issues, feature requests, or improvements to this single-file application.

---

**Happy news exploring! 🎉**