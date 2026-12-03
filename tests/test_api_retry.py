import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from PIL import Image

from ocr_pipeline.adapters.claude_ocr import ClaudeOCRAdapter
from ocr_pipeline.adapters.deepseek_ocr import DeepSeekOCRAdapter
from ocr_pipeline.adapters.gemini_ocr import GeminiOCRAdapter
from ocr_pipeline.adapters.openai_ocr import OpenAIOCRAdapter
from ocr_pipeline.api_retry import APIRequestPolicy
from ocr_pipeline.steps.step4_ocr_pages import Step4Error
from ocr_pipeline.steps.step7_describe_images import GeminiVertexAIAdapter


class APIError(Exception):
    def __init__(self, status: int, field: str = "status_code") -> None:
        super().__init__("provider error")
        if field == "response":
            self.response = SimpleNamespace(status_code=status)
        else:
            setattr(self, field, status)


class APIRetryTests(unittest.TestCase):
    @patch("ocr_pipeline.api_retry.time.sleep")
    def test_backoff_exhaustion_and_no_retry_other_errors(self, sleep: Mock) -> None:
        policy = APIRequestPolicy()
        request = Mock(side_effect=APIError(429, "code"))
        with self.assertRaises(APIError):
            policy.call(request, (APIError,), "Gemini")
        self.assertEqual(request.call_count, 4)
        self.assertEqual(sleep.call_args_list, [call(10), call(20), call(40)])
        sleep.reset_mock()
        request = Mock(side_effect=APIError(400))
        with self.assertRaises(APIError):
            policy.call(request, (APIError,), "Gemini")
        self.assertEqual(request.call_count, 1)
        self.assertEqual(sleep.call_args_list, [call(10)])

    @patch("ocr_pipeline.api_retry.time.sleep")
    def test_gemini_reports_429_after_retries(self, sleep: Mock) -> None:
        adapter = GeminiOCRAdapter.__new__(GeminiOCRAdapter)
        adapter.language = "vi"
        adapter.model_version = "test"
        adapter.thinking_level = "low"
        adapter._request_policy = APIRequestPolicy()
        adapter._request_errors = (APIError,)
        setattr(adapter, "_types", SimpleNamespace(
            Part=SimpleNamespace(from_bytes=lambda **kw: kw),
            GenerateContentConfig=lambda **kw: kw,
            ThinkingConfig=lambda **kw: kw,
        ))
        request = Mock(side_effect=APIError(429, "code"))
        adapter._client = SimpleNamespace(models=SimpleNamespace(generate_content=request))
        with TemporaryDirectory() as directory:
            page = Path(directory) / "page.png"
            Image.new("RGB", (10, 10), "white").save(page)
            with self.assertRaisesRegex(Step4Error, "status 429"):
                adapter.recognize(page)
        self.assertEqual(request.call_count, 4)
        self.assertEqual(sleep.call_args_list, [call(10), call(20), call(40)])

    @patch("ocr_pipeline.api_retry.time.sleep")
    def test_all_api_adapters_retry_429_and_pace_pages(self, sleep: Mock) -> None:
        gemini_result = SimpleNamespace(model_dump=lambda **kw: {
            "candidates": [{"finish_reason": "STOP", "content": {"parts": [{"text": "ok"}]}}]
        })
        openai_result = SimpleNamespace(model_dump=lambda **kw: {
            "status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
            ]
        })
        claude_raw = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}]}
        claude_result = SimpleNamespace(model_dump=lambda **kw: claude_raw)
        deepseek_result = SimpleNamespace(raise_for_status=lambda: None, json=lambda: claude_raw)
        vertex_result = SimpleNamespace(text='{"alt_text":"ok","mermaid":null}')
        fake_types = SimpleNamespace(
            Part=SimpleNamespace(from_bytes=lambda **kw: kw),
            GenerateContentConfig=lambda **kw: kw,
            ThinkingConfig=lambda **kw: kw,
        )
        with TemporaryDirectory() as directory:
            page = Path(directory) / "page.png"
            Image.new("RGB", (10, 10), "white").save(page)
            for name, cls, result, field in (
                ("Gemini", GeminiOCRAdapter, gemini_result, "code"),
                ("OpenAI", OpenAIOCRAdapter, openai_result, "status_code"),
                ("Claude", ClaudeOCRAdapter, claude_result, "status_code"),
                ("DeepSeek", DeepSeekOCRAdapter, deepseek_result, "response"),
                ("Vertex AI", GeminiVertexAIAdapter, vertex_result, "code"),
            ):
                with self.subTest(provider=name):
                    sleep.reset_mock()
                    adapter = cls.__new__(cls)
                    setattr(adapter, "_request_policy", APIRequestPolicy())
                    request = Mock(side_effect=[APIError(429, field), result, result])
                    if name == "Gemini":
                        adapter.language = "vi"
                        adapter.model_version = "test"
                        adapter.thinking_level = "low"
                        adapter._request_errors = (APIError,)
                        adapter._types = fake_types
                        adapter._client = SimpleNamespace(
                            models=SimpleNamespace(generate_content=request)
                        )
                    elif name == "OpenAI":
                        adapter.language = "vi"
                        adapter.model_version = "test"
                        adapter._api_error = APIError
                        adapter._client = SimpleNamespace(
                            responses=SimpleNamespace(create=request)
                        )
                    elif name == "Claude":
                        adapter.language = "vi"
                        adapter.model_version = "test"
                        adapter._api_error = APIError
                        adapter._client = SimpleNamespace(
                            messages=SimpleNamespace(create=request)
                        )
                    elif name == "DeepSeek":
                        adapter.language = "vi"
                        adapter.model_version = "test"
                        adapter._http_error = APIError
                        adapter._api_key = "test-key"
                        adapter._client = SimpleNamespace(post=request)
                    else:
                        adapter.model_name = "test"
                        adapter._api_error = APIError
                        adapter._types = fake_types
                        adapter._client = SimpleNamespace(
                            models=SimpleNamespace(generate_content=request)
                        )
                    operation = getattr(adapter, "describe" if name == "Vertex AI" else "recognize")
                    operation(page)
                    operation(page)
                    self.assertEqual(request.call_count, 3)
                    self.assertEqual(sleep.call_args_list, [call(10), call(10)])


if __name__ == "__main__":
    unittest.main()
