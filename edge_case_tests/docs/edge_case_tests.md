# Edge-case test matrix (SCRUM-94)

Run all of them with one command: `py -m pytest edge_case_tests -q`
Gemini is mocked in every test (scripted replies / fake embedder), so the suite uses **no API quota**.
PDFs are real files made with PyMuPDF during the test, so the real extraction code runs.

| # | Case | Test | Input / mocked condition | Expected behaviour (message the student sees) |
|---|------|------|--------------------------|-----------------------------------------------|
| 1 | Empty PDF | `test_01_empty_pdf` | 0-byte `empty.pdf` | Rejected: "The file is empty (0 bytes)". No embedding call, library unchanged. |
| 2 | Scanned PDF (no text) | `test_02_scanned_pdf_without_text` | PDF whose pages are only images | Rejected: "No selectable text found (scanned or empty PDF); nothing to index". No embedding call. |
| 3 | Corrupted file | `test_03_corrupted_pdf` | `%PDF` header followed by garbage bytes | Rejected: "Invalid or corrupted PDF file". No stack trace. |
| 4 | Non-PDF upload | `test_04_non_pdf_upload` | `notes.txt`; a zip/pptx renamed to `.pdf` | Rejected: "The file is not a PDF". |
| 5 | More than 3 files | `test_05_more_than_3_files` | 4 valid PDFs in one batch | First 3 ingested; 4th rejected: "Only 3 PDFs can be ingested at once; ingest this file in another batch". |
| 6 | Duplicate upload | `test_06_duplicate_upload` | Same PDF again, and the same bytes under another name | Skipped: "Already ingested as '…' (cache hit, no API quota used)". 0 API calls. |
| 7 | Document too short for a quiz | `test_07_document_too_short_for_a_quiz` | One-sentence PDF, quiz of 5 | Status `not_enough_content`: "Not enough content to make a quiz from this material." Gemini not called. |
| 8 | Unrelated question | `test_08_unrelated_question` | "best biryani recipe in Lahore?" against a networks PDF | Retriever finds nothing ("no relevant content found"); answer: "This information is not contained in the document." Gemini not called. |
| 9 | Empty question | `test_09_empty_question` | `""`, spaces, tab/newline | "Please type a question". No API call. |
| 10 | Missing API key | `test_10_missing_api_key` | no / empty / blank `GEMINI_API_KEY` | ConfigError: "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key from https://aistudio.google.com/apikey". Key never printed. |
| 11 | Rate limit (429) | `test_11_rate_limit_429` | Mocked `ClientError(429 RESOURCE_EXHAUSTED)` | Chat and quiz: "Rate limit reached, please wait and try again." With SCRUM-53: 3 retries (2 s, 4 s, 8 s), then "Free-tier limit reached, please wait a minute and try again." |
| 12 | Malformed quiz JSON | `test_12_malformed_quiz_json` (+ 12b, 12c) | Not JSON, wrong shape, cut-off JSON, 3 options instead of 4 | One retry, then status `error`: "Gemini returned an invalid quiz twice. Please try again in a moment." A good reply on the retry is used (12b). Bad questions are dropped (12c). |

Every case: no crash, no stack trace shown, no live API call.
