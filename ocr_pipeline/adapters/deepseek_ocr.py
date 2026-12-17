import base64
import importlib
import os
from pathlib import Path

from ocr_pipeline.api_retry import APIRequestPolicy
from ocr_pipeline.adapters.claude_ocr import ClaudeOCRAdapter
from ocr_pipeline.adapters.external_ocr import (
    SUPPORTED_LANGUAGES,
    page_png,
    transcription_prompt,
)
from ocr_pipeline.steps.step4_ocr_pages import PageOCRContent, Step4Error


class DeepSeekOCRAdapter(ClaudeOCRAdapter):
    """Transcribe a page with DeepSeek's image-capable Messages API."""

    model_name = "DeepSeek API OCR"
    provider_name = "DeepSeek"

    def __init__(self, language: str = "vi", model: str = "deepseek-flash") -> None:
        if language not in SUPPORTED_LANGUAGES:
            raise Step4Error(f"Unsupported DeepSeek OCR language: {language}")
        if not model.strip():
            raise Step4Error("A DeepSeek model name is required.")
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key or not api_key.strip():
            raise Step4Error("Set DEEPSEEK_API_KEY in the environment.")
        try:
            httpx = importlib.import_module("httpx")
        except ModuleNotFoundError as exc:
            raise Step4Error(
                "DeepSeek OCR requires the optional dependency: "
                "python -m pip install -e '.[deepseek]'"
            ) from exc
        self._http_error = httpx.HTTPError
        self._request_policy = APIRequestPolicy()
        self._api_key = api_key
        self._client = httpx.Client(timeout=600.0, follow_redirects=False)
        self.model_version = model
        self.language = language
        self.configuration = {"deepseek_model": model, "temperature": 0}

    def recognize(self, image_path: Path) -> tuple[PageOCRContent, object]:
        image_data = base64.b64encode(page_png(image_path, self.provider_name)).decode("ascii")

        def send_request():
            response = self._client.post(
                "https://api.deepseek.com/anthropic/v1/messages",
                headers={"x-api-key": self._api_key, "anthropic-version": "2023-06-01"},
                json={
                    "model": self.model_version,
                    "max_tokens": 8192,
                    "temperature": 0,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": image_data,
                                },
                            },
                            {"type": "text", "text": transcription_prompt(self.language)},
                        ],
                    }],
                },
            )
            response.raise_for_status()
            return response

        try:
            response = self._request_policy.call(
                send_request, (self._http_error,), self.provider_name
            )
        except self._http_error as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            suffix = f" (status {status})" if type(status) is int else ""
            raise Step4Error(
                f"DeepSeek OCR request failed{suffix}: {type(exc).__name__}"
            ) from exc
        try:
            raw = response.json()
        except ValueError as exc:
            raise Step4Error("DeepSeek OCR response is not valid JSON.") from exc
        if not isinstance(raw, dict):
            raise Step4Error("DeepSeek OCR response must be a JSON object.")
        return self._parse_response(raw), raw
