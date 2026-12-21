# SchemeSathi

Ask about an Indian government scheme in Hindi or English, get an answer with the page it came from.

Government scheme documents are written in English, published as long PDFs, and read by people who often do not read English. SchemeSathi takes the official documents, finds the passages that answer the question, and replies in the language the question was asked in, citing the page.

## How it works

The documents are English. A Hindi question cannot be matched against English text by keyword, so the question is translated to English for the search only. Retrieval runs over the English passages, and the answer is written back in the language the question came in. That split is the whole design: translation for search, not for the answer.

1. `load_corpus()` reads every PDF in `data/`, splits each page into overlapping ~900 character passages, and keeps the file name and page number with each one.
2. `to_english()` translates the question if it is Hindi. Detection is Devanagari ratio, not a language model, so it costs nothing.
3. `retrieve()` scores passages with BM25, the standard keyword ranking function. No embeddings, no vector database, no model download, so the app starts in seconds on a free host.
4. The answer is written by the model using only those passages, in the question's language, with `[n]` citations that map to a file and page.

## Documents included

`data/pmkisan-guidelines.pdf` and `data/pmkisan-faq.pdf`, both published by pmkisan.gov.in.

To use another scheme, drop its PDF in `data/` and restart. Nothing else changes.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then put your real Groq key in .env
streamlit run app.py
```

Free key from console.groq.com. The model is `openai/gpt-oss-120b`. If Groq fails and `OPENROUTER_API_KEY` is set, the same prompt goes to OpenRouter.

## Limits

BM25 matches words, not meaning, so a question phrased very differently from the document can miss. The answer is only as good as the passages retrieved, and the app says plainly when the documents do not contain the answer. Hindi questions depend on the translation step, which is a model call and can be imperfect on scheme-specific terms.
