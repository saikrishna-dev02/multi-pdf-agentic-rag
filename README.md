# PDF Research Assistant

Upload up to three PDFs or load the included sample. Gemini can call a search tool
to retrieve passages from a session-specific vector index. Follow-up questions use
LangGraph conversation memory. The sample covers writing Python CSV files.

## Local development

Use Python 3.12. Install with `python -m pip install -r requirements.txt`.
Set `GOOGLE_API_KEY` in a local `.env` file, then run `python -m streamlit run app.py`.

## Deploy on Streamlit Community Cloud

Push these files, including the PDF and hidden configuration files, to GitHub.
In Streamlit Community Cloud, create an app using the repository's default branch
and `app.py`. Select Python 3.12 in Advanced settings and add the following entry
under Secrets, replacing the placeholder there:

```toml
GOOGLE_API_KEY = "your-key-here"
```

Deploy and open the public URL while signed out. Load the sample PDF, ask
“How do I write a CSV file in Python?”, then ask “Why use newline=''?”.
Verify that the answer cites the sample page and that the follow-up uses the
conversation context. Visitors share the configured Gemini project's API quota.
