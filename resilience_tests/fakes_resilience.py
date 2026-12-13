"""A fake google-genai client: scripted replies or errors. No real API calls."""

from types import SimpleNamespace

from google.genai import errors

KEY = "AIzaSyTESTONLY0000000000000000000abcd"


def rate_limit():
    return errors.ClientError(429, {"error": {"code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED"}})


def bad_key():
    return errors.ClientError(400, {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                                              "status": "INVALID_ARGUMENT"}})


def server_busy():
    return errors.ServerError(503, {"error": {"code": 503, "message": "The model is overloaded", "status": "UNAVAILABLE"}})


class ReadTimeout(Exception):  # same class name as httpx's timeout
    pass


def text(t):
    return SimpleNamespace(text=t)


class FakeSdk:
    def __init__(self, *replies, embed_replies=()):
        self.replies, self.embed_replies = list(replies), list(embed_replies)
        self.calls, self.embed_calls = [], []
        self.models = SimpleNamespace(generate_content=self._generate, embed_content=self._embed)

    def _next(self, queue, default):
        item = queue.pop(0) if queue else default
        if isinstance(item, BaseException):
            raise item
        return item

    def _generate(self, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._next(self.replies, text("OK"))

    def _embed(self, model, contents, config=None):
        self.embed_calls.append(list(contents))
        default = SimpleNamespace(embeddings=[SimpleNamespace(values=[float(len(t)), 1.0]) for t in contents])
        return self._next(self.embed_replies, default)
