# Streamlit chat with sources

Extension of the earlier upload UI and SCRUM-47 summarizer package. The included DemoIndex and keyword retrieval are deliberately local stubs; they are not the project's production vector store or RetrieverAgent. The actual repository was not accessible. Do not overwrite existing production files blindly; review diffs and merge on a feature branch.

## Windows CMD
From the project root after extracting the archive:

```
py -m pip install -r requirements-ui.txt
py -m pytest tests/test_chat.py tests/test_chat_ui.py tests/test_document_registry.py tests/test_summarizer.py -v
py -m streamlit run app.py
```

Keep GEMINI_API_KEY (or GOOGLE_API_KEY) and GEMINI_MODEL in your existing .env. Ensure .env and .summary_cache/ are ignored and not tracked; never commit credentials. The app reads .env without displaying the key. Existing project healthcheck: `py healthcheck.py`. A generation 404 must be resolved by selecting an available configured model before live testing.

## Live benchmark
Choose two different text-based PDFs (<=20 pages), and three questions with known answers in their contents. Run:

```
py benchmark_chat.py "networks.pdf" "graphics.pdf" "What is UDP?" "What is rasterization?" "What is TCP?" > evidence\chat-live.txt
```

Adapt questions to the actual PDFs. Check the answer accuracy and page numbers manually. A PASS requires three successful sourced answers <=15 seconds and a successful summary; this does not prove factual correctness or production vector-index performance. Run again after integrating production adapters. Save screenshots of startup, upload, 3 answers spanning 2 documents, selected document summary, fallback, rate limit (mock if necessary, label it), and PR. Do not label mock results as live.

## Production integration
`ChatService` accepts retrieve(question, doc_id_or_None), generate(prompt), summarize(doc_id). Replace `demo_retrieve` in chat_adapters.py with an adapter to the real RetrieverAgent; normalize its accepted above-threshold chunks to dictionaries containing document_id, document_name, page_number (1-based) and text. Return an empty list when retrieval finds nothing. Preserve the actual source pages. Replace DemoIndex in app.py with the production ingestion/manifest/index adapter; ensure its list/remove behavior and summary chunk loading match the real backend. The included SummarizerAgent is the earlier implementation, unchanged. Its live duration and word count remain unverified. The chat only accepts model-provided citation IDs that refer to retrieved chunks, but grounding accuracy still requires manual evaluation.

## Git
Use the actual Jira story ID (not supplied). Create a feature branch, stage only reviewed source/test files, commit with the Jira ID, push and open a PR. Do not merge before review or mark Done before live startup, integration, healthcheck and latency evidence are complete.
