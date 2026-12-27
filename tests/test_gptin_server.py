import json
import unittest
from threading import Event, Thread

from fastapi.testclient import TestClient
from scripts.server import create_app


def fake(req):
    if req.messages[0].content == "too long":
        raise ValueError("context")
    def generate(emit):
        if emit:
            emit("Hi")
            emit(" there")
        return "Hi there", "stop", {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
    return generate


app = create_app(fake)
url = "/v1/chat/completions"
body = {"model": "gptin", "messages": [{"role": "user", "content": "hello"}]}


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_discovery(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ready")
        self.assertEqual(self.client.get("/v1/models").json()["data"][0]["id"], "gptin")

    def test_completion(self):
        result = self.client.post(url, json=body).json()
        self.assertEqual(result["choices"][0]["message"]["content"], "Hi there")
        self.assertEqual(result["usage"]["total_tokens"], 6)

    def test_stream(self):
        result = self.client.post(url, json=dict(body, stream=True, stream_options={"include_usage": True}))
        chunks = result.text.strip().split("\n\n")
        self.assertEqual(chunks.pop(), "data: [DONE]")
        data = [json.loads(c[6:]) for c in chunks]
        self.assertEqual(data[-1]["usage"]["completion_tokens"], 2)
        self.assertEqual(data[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual("".join(c["choices"][0]["delta"].get("content","") for c in data[:-1]), "Hi there")

    def test_validation_and_recovery(self):
        for field in ({"messages":[]}, {"max_tokens":-1}, {"tools":[]},
                      {"messages":[{"role":"user","content":"too long"}]}):
            self.assertEqual(self.client.post(url, json={**body, **field}).status_code, 400)
        self.assertEqual(self.client.post(url, json=dict(body, model="unknown")).status_code, 404)
        self.assertEqual(self.client.post(url, json=body).status_code, 200)

    def test_busy(self):
        ready, release = Event(), Event()
        def prepare(req):
            ready.set()
            release.wait(5)
            return fake(req)
        client = TestClient(create_app(prepare))
        thread = Thread(target=client.post, args=(url,), kwargs={"json": body})
        thread.start()
        try:
            self.assertTrue(ready.wait(3))
            self.assertEqual(client.post(url, json=body).status_code, 429)
        finally:
            release.set()
            thread.join()
