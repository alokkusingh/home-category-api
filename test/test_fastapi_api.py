import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from openai_compatible_api import app
from interface.grpc.servicer.expenseCategorizerServer import ExpensePrediction


class FastApiApiTest(unittest.TestCase):
    def test_chat_completion_categorizes_json_transaction(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with self.assertLogs("openai_compatible_api", level="WARNING") as captured_logs:
            with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
                with TestClient(app) as client:
                    response = client.post("/v1/chat/completions", json={
                        "model": "expense-classifier",
                        "messages": [{
                            "role": "user",
                            "content": '{"head": "Chicken", "comment": "Market", "amount": 450}',
                        }],
                    })

        self.assertEqual(response.status_code, 200)
        self.assertIn("Request payload:", captured_logs.output[0])
        self.assertIn("Chicken", captured_logs.output[0])
        body = response.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["model"], "expense-classifier")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["choices"][0]["message"]["role"], "assistant")
        self.assertEqual(
            body["choices"][0]["message"]["content"],
            '{"category": "Grocery", "confidence": 0.91, "needs_review": false}',
        )
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )

    def test_v1_logs_payload_when_request_validation_returns_422(self):
        categorizer = unittest.mock.Mock()

        with self.assertLogs("openai_compatible_api", level="WARNING") as captured_logs:
            with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
                with TestClient(app) as client:
                    response = client.post("/v1", json={
                        "model": "expense-classifier",
                        "messages": [{"role": "user"}],
                        "payload_marker": "request-body-visible",
                    })

        self.assertEqual(response.status_code, 422)
        self.assertIn("Request payload:", captured_logs.output[0])
        self.assertIn("request-body-visible", captured_logs.output[0])
        categorizer.predict_transaction.assert_not_called()

    def test_chat_completion_accepts_unprefixed_openai_route(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/chat/completions", json={
                    "model": "expense-classifier",
                    "messages": [{
                        "role": "user",
                        "content": '{"head": "Chicken", "comment": "Market", "amount": 450}',
                    }],
                })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["object"], "chat.completion")
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )

    def test_chat_completion_accepts_v1_base_route(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "expense-classifier",
                    "messages": [{
                        "role": "user",
                        "content": '{"head": "Chicken", "comment": "Market", "amount": 450}',
                    }],
                })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["object"], "chat.completion")
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )

    def test_v1_accepts_completion_prompt_when_messages_are_missing(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "expense-classifier",
                    "prompt": '{"head": "Chicken", "comment": "Market", "amount": 450}',
                })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["object"], "text_completion")
        self.assertEqual(
            response.json()["choices"][0]["text"],
            '{"category": "Grocery", "confidence": 0.91, "needs_review": false}',
        )
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )

    def test_v1_accepts_litellm_wrapped_prompt_array(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Other",
            confidence=0.5,
            needs_review=True,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "openai/expense-classifier",
                    "params": {
                        "prompt": ["What's 1 + 1?"],
                        "max_tokens": 16,
                        "temperature": None,
                        "top_p": None,
                        "top_k": None,
                    },
                })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["object"], "text_completion")
        self.assertEqual(
            response.json()["data"][0]["output"][0],
            '{"category": "Other", "confidence": 0.5, "needs_review": true}',
        )
        self.assertEqual(
            response.json()["choices"][0]["text"],
            '{"category": "Other", "confidence": 0.5, "needs_review": true}',
        )
        categorizer.predict_transaction.assert_called_once_with(
            head="What's 1 + 1?",
            comment="",
            amount=0.0,
        )

    def test_v1_extracts_transaction_json_embedded_in_litellm_prompt(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        prompt = "    ]\n} Bills {\"head\":\"Chicken\",\"comment\":\"Market\",\"amount\":450}'"
        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "openai/expense-classifier",
                    "params": {"prompt": [prompt]},
                })

        self.assertEqual(response.status_code, 200)
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )

    def test_v1_uses_latest_transaction_from_serialized_litellm_prompt(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Entertainment",
            confidence=0.91,
            needs_review=False,
        )

        prompt = (
            '{"model":"expense-categorizer","stream":false,'
            '"format":{"type":"string","enum":["Bills","Entertainment"]},'
            '"messages":[{"role":"user","content":"Head: Hotter recho | '
            'Comment: debited to VPA hotstaronline ybl JioHotstar | '
            'Amount: \\\\u20b9149.00"}]} '
            'Bills {"head":"Chicken","comment":"Market","amount":450} '
            '{"head":"Diswasher","comment":"","amount":45000} '
            '{"head":"Chicken","comment":"","amount":500}'
        )
        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "openai/expense-classifier",
                    "params": {"prompt": [prompt]},
                })

        self.assertEqual(response.status_code, 200)
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="",
            amount=500.0,
        )

    def test_v1_accepts_input_messages_when_messages_and_prompt_are_missing(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "expense-classifier",
                    "input": [{
                        "role": "user",
                        "content": [{
                            "type": "input_text",
                            "text": '{"head": "Chicken", "comment": "Market", "amount": 450}',
                        }],
                    }],
                })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["object"], "text_completion")
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )

    def test_v1_accepts_transaction_fields_at_request_root(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "expense-classifier",
                    "head": "Chicken",
                    "comment": "Market",
                    "amount": 450,
                })

        self.assertEqual(response.status_code, 200)
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )

    def test_v1_accepts_nested_transaction_when_messages_are_missing(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "expense-classifier",
                    "transaction": {
                        "head": "Chicken",
                        "comment": "Market",
                        "amount": 450,
                    },
                })

        self.assertEqual(response.status_code, 200)
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )

    def test_v1_finds_transaction_in_unrecognized_request_wrapper(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "expense-classifier",
                    "data": {
                        "payload": {
                            "transaction": {
                                "head": "Chicken",
                                "comment": "Market",
                                "amount": 450,
                            },
                        },
                    },
                })

        self.assertEqual(response.status_code, 200)
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )

    def test_v1_rejects_request_without_messages_or_prompt(self):
        categorizer = unittest.mock.Mock()
        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={"model": "expense-classifier"})

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["detail"],
            "Provide messages, prompt, input, a transaction object, transaction fields, or a nested JSON transaction.",
        )
        categorizer.predict_transaction.assert_not_called()

    def test_chat_completion_rejects_non_json_user_message(self):
        categorizer = unittest.mock.Mock()
        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1/chat/completions", json={
                    "model": "expense-classifier",
                    "messages": [{"role": "user", "content": "Chicken from the market"}],
                })

        self.assertEqual(response.status_code, 422)
        categorizer.predict_transaction.assert_not_called()

    def test_chat_completion_streams_openai_compatible_sse(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1/chat/completions", json={
                    "model": "expense-classifier",
                    "messages": [{
                        "role": "user",
                        "content": '{"head": "Chicken"}',
                    }],
                    "stream": True,
                })

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        events = [
            line.removeprefix("data: ")
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        self.assertEqual([chunk["object"] for chunk in chunks], [
            "chat.completion.chunk",
            "chat.completion.chunk",
            "chat.completion.chunk",
        ])
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant"})
        self.assertEqual(
            chunks[1]["choices"][0]["delta"]["content"],
            '{"category": "Grocery", "confidence": 0.91, "needs_review": false}',
        )
        self.assertEqual(chunks[2]["choices"][0]["finish_reason"], "stop")
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="",
            amount=0.0,
        )

    def test_v1_streams_litellm_prompt_as_completion_sse(self):
        categorizer = unittest.mock.Mock()
        categorizer.predict_transaction.return_value = ExpensePrediction(
            category="Grocery",
            confidence=0.91,
            needs_review=False,
        )

        with patch("openai_compatible_api.ExpenseCategorizerServer", return_value=categorizer):
            with TestClient(app) as client:
                response = client.post("/v1", json={
                    "model": "openai/expense-classifier",
                    "params": {
                        "prompt": ['{"head":"Chicken","comment":"Market","amount":450}'],
                    },
                    "stream": True,
                })

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        events = [
            line.removeprefix("data: ")
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        self.assertEqual(chunks[0]["object"], "text_completion")
        self.assertEqual(
            chunks[0]["choices"][0]["text"],
            '{"category": "Grocery", "confidence": 0.91, "needs_review": false}',
        )
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        categorizer.predict_transaction.assert_called_once_with(
            head="Chicken",
            comment="Market",
            amount=450.0,
        )


if __name__ == "__main__":
    unittest.main()