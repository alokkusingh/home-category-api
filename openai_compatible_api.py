import json
import logging
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError

from interface.grpc.servicer.expenseCategorizerServer import ExpenseCategorizerServer

_DEFAULT_MODEL_PATH = "model/expense-pipeline.joblib"
logger = logging.getLogger(__name__)
_PAYLOAD_LOG_PATHS = {"/v1", "/v1/chat/completions", "/chat/completions"}


class RequestPayloadLoggingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in _PAYLOAD_LOG_PATHS
        ):
            await self.app(scope, receive, send)
            return

        messages = []
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] != "http.request" or not message.get("more_body", False):
                break

        payload = b"".join(
            message.get("body", b"")
            for message in messages
            if message["type"] == "http.request"
        )
        logger.warning("Request payload: %s", payload.decode("utf-8", errors="replace"))

        message_index = 0

        async def replay_receive():
            nonlocal message_index
            if message_index < len(messages):
                message = messages[message_index]
                message_index += 1
                return message
            return await receive()

        await self.app(scope, replay_receive, send)


class ChatMessage(BaseModel):
    role: str
    content: Union[List[Dict[str, Any]], Dict[str, Any], str]


class ChatCompletionRequest(BaseModel):
    model: str
    messages: Optional[List[ChatMessage]] = None
    prompt: Optional[str] = None
    input: Optional[Union[List[Dict[str, Any]], Dict[str, Any], str]] = None
    transaction: Optional[Dict[str, Any]] = None
    head: Optional[str] = None
    comment: Optional[str] = None
    amount: Optional[float] = None
    stream: bool = False
    params: Optional[Dict[str, Any]] = None

    class Config:
        extra = "allow"


class Transaction(BaseModel):
    head: str
    comment: str = ""
    amount: float = 0.0


def _transaction_from_data(data: Dict[str, Any]) -> Transaction:
    try:
        transaction = Transaction(**data)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not math.isfinite(transaction.amount):
        raise HTTPException(status_code=422, detail="amount must be a finite number.")
    return transaction


def _transaction_from_embedded_json(prompt: str) -> Optional[Transaction]:
    decoder = json.JSONDecoder()
    transaction = None
    for index, character in enumerate(prompt):
        if character != "{":
            continue
        try:
            transaction_data, _ = decoder.raw_decode(prompt, index)
        except json.JSONDecodeError:
            continue
        if isinstance(transaction_data, dict) and "head" in transaction_data:
            transaction = _transaction_from_data(transaction_data)
    return transaction


def _transaction_from_labeled_text(text: str) -> Optional[Transaction]:
    text = re.sub(
        r"\\u([0-9a-fA-F]{4})",
        lambda match: chr(int(match.group(1), 16)),
        text,
    )
    match = re.fullmatch(
        r"\s*Head\s*:\s*(.*?)\s*\|\s*Comment\s*:\s*(.*?)\s*\|\s*Amount\s*:\s*(.*?)\s*",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match is None:
        return None

    amount_match = re.search(r"[-+]?\s*\d[\d,]*(?:\.\d+)?", match.group(3))
    if amount_match is None:
        return None

    amount = float(amount_match.group().replace(",", "").replace(" ", ""))
    return _transaction_from_data({
        "head": match.group(1).strip(),
        "comment": match.group(2).strip(),
        "amount": amount,
    })


def _transaction_from_chat_request(data: Dict[str, Any]) -> Optional[Transaction]:
    messages = data.get("messages")
    if not isinstance(messages, list):
        return None

    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue

        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
                and part.get("type") in ("text", "input_text")
                and isinstance(part.get("text"), str)
            )
        if isinstance(content, dict) and "head" in content:
            return _transaction_from_data(content)
        if not isinstance(content, str):
            continue

        try:
            transaction_data = json.loads(content)
        except json.JSONDecodeError:
            transaction_data = None
        if isinstance(transaction_data, dict) and "head" in transaction_data:
            return _transaction_from_data(transaction_data)

        labeled_transaction = _transaction_from_labeled_text(content)
        if labeled_transaction is not None:
            return labeled_transaction
        return Transaction(head=content.strip())

    return None


def _transaction_from_embedded_chat_request(prompt: str) -> Optional[Transaction]:
    decoder = json.JSONDecoder()
    for index, character in enumerate(prompt):
        if character != "{":
            continue
        try:
            request_data, _ = decoder.raw_decode(prompt, index)
        except json.JSONDecodeError:
            continue
        if isinstance(request_data, dict):
            transaction = _transaction_from_chat_request(request_data)
            if transaction is not None:
                return transaction
    return None


def _transaction_from_completion_prompt(prompt: Any) -> Transaction:
    if isinstance(prompt, list):
        if len(prompt) != 1:
            raise HTTPException(status_code=422, detail="A single prompt string is required.")
        prompt = prompt[0]

    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(status_code=422, detail="A non-empty prompt string is required.")

    try:
        transaction_data = json.loads(prompt)
    except json.JSONDecodeError:
        embedded_transaction = _transaction_from_embedded_json(prompt)
        if embedded_transaction is not None:
            return embedded_transaction
        embedded_chat_request = _transaction_from_embedded_chat_request(prompt)
        if embedded_chat_request is not None:
            return embedded_chat_request
        return Transaction(head=prompt.strip())

    if isinstance(transaction_data, dict):
        if "head" in transaction_data:
            return _transaction_from_data(transaction_data)
        transaction = _transaction_from_chat_request(transaction_data)
        if transaction is not None:
            return transaction
    return Transaction(head=prompt.strip())


def _transaction_from_messages(messages: List[ChatMessage]) -> Transaction:
    for message in reversed(messages):
        if message.role != "user":
            continue

        content = message.content
        if isinstance(content, list):
            content = "".join(
                part.get("text", "")
                for part in content
                if part.get("type") in ("text", "input_text") and isinstance(part.get("text"), str)
            )

        if isinstance(content, str):
            try:
                content = json.loads(content)
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="The latest user message must contain a JSON transaction object.",
                ) from exc

        if not isinstance(content, dict):
            raise HTTPException(
                status_code=422,
                detail="The latest user message must contain a JSON transaction object.",
            )

        return _transaction_from_data(content)

    raise HTTPException(status_code=422, detail="A user message with transaction data is required.")


def _transaction_from_request(request: ChatCompletionRequest) -> Transaction:
    if request.messages is not None:
        return _transaction_from_messages(request.messages)
    if request.prompt is not None:
        return _transaction_from_messages([ChatMessage(role="user", content=request.prompt)])
    if request.input is not None:
        if isinstance(request.input, dict):
            return _transaction_from_data(request.input)
        if isinstance(request.input, list):
            return _transaction_from_messages([ChatMessage(**message) for message in request.input])
        return _transaction_from_messages([ChatMessage(role="user", content=request.input)])
    if request.transaction is not None:
        return _transaction_from_data(request.transaction)
    if request.head is not None:
        return _transaction_from_data({
            "head": request.head,
            "comment": request.comment or "",
            "amount": request.amount or 0.0,
        })
    if request.params is not None and "prompt" in request.params:
        return _transaction_from_completion_prompt(request.params["prompt"])

    known_fields = {
        "model", "messages", "prompt", "input", "transaction", "head", "comment", "amount", "stream", "params",
    }
    values = [value for key, value in request.__dict__.items() if key not in known_fields]
    if request.params is not None:
        values.extend(value for key, value in request.params.items() if key != "prompt")
    while values:
        value = values.pop()
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                continue

        if isinstance(value, dict):
            if "head" in value:
                return _transaction_from_data(value)
            values.extend(value.values())
        elif isinstance(value, list):
            values.extend(value)

    raise HTTPException(
        status_code=422,
        detail="Provide messages, prompt, input, a transaction object, transaction fields, or a nested JSON transaction.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv("MODEL_PATH", _DEFAULT_MODEL_PATH)
    app.state.categorizer = ExpenseCategorizerServer(model_path=model_path)
    yield
    app.state.categorizer = None


app = FastAPI(
    title="Home Category API",
    description="OpenAI-compatible API for expense categorization through LiteLLM.",
    lifespan=lifespan,
)
app.add_middleware(RequestPayloadLoggingMiddleware)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/v1/models")
@app.get("/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": "expense-classifier", "object": "model", "owned_by": "home-category-api"}],
    }


def _stream_completion_response(
    request: ChatCompletionRequest,
    content: str,
) -> StreamingResponse:
    is_chat_completion = request.messages is not None
    completion_id = f"chatcmpl-{uuid.uuid4().hex}" if is_chat_completion else f"cmpl-{uuid.uuid4().hex}"
    object_type = "chat.completion.chunk" if is_chat_completion else "text_completion"
    created = int(time.time())

    def stream_events():
        if is_chat_completion:
            chunks = [
                {"delta": {"role": "assistant"}, "finish_reason": None},
                {"delta": {"content": content}, "finish_reason": None},
                {"delta": {}, "finish_reason": "stop"},
            ]
            for choice in chunks:
                yield "data: " + json.dumps({
                    "id": completion_id,
                    "object": object_type,
                    "created": created,
                    "model": request.model,
                    "choices": [{"index": 0, **choice}],
                }) + "\n\n"
        else:
            for text, finish_reason in ((content, None), ("", "stop")):
                yield "data: " + json.dumps({
                    "id": completion_id,
                    "object": object_type,
                    "created": created,
                    "model": request.model,
                    "choices": [{
                        "text": text,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }],
                }) + "\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
@app.post("/v1")
def create_chat_completion(request: ChatCompletionRequest):
    transaction = _transaction_from_request(request)
    prediction = app.state.categorizer.predict_transaction(
        head=transaction.head,
        comment=transaction.comment,
        amount=transaction.amount,
    )
    content = json.dumps({
        "category": prediction.category,
        "confidence": prediction.confidence,
        "needs_review": prediction.needs_review,
    })

    if request.stream:
        return _stream_completion_response(request, content)

    if request.messages is None:
        return {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [{
                "text": content,
                "index": 0,
                "logprobs": None,
                "finish_reason": "stop",
            }],
            "data": [{
                "prompt": transaction.head,
                "output": [content],
                "params": request.params or {},
            }],
            "message": "ok",
        }

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
    }