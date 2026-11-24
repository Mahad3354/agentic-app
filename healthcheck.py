"""Run the Google AI API healthcheck: `python healthcheck.py` -> PASS or FAIL."""

import sys

from gemini_embeddings.healthcheck import main

if __name__ == "__main__":
    sys.exit(main())
