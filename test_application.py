"""应用模块测试：真实模型推理 + 模拟 DeepSeek HTTP 响应。"""

from __future__ import annotations

import unittest
from io import BytesIO
from unittest.mock import Mock, patch

import requests
import torch
from PIL import Image
from torchvision import transforms

from inference import (
    BASE_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DefectClassifier,
    open_uploaded_image,
)
from llm_service import LLMServiceError, analyze_with_deepseek, build_messages


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.classifier = DefectClassifier()
        sample_paths = sorted((BASE_DIR / "data" / "images").glob("*.jpg"))
        if sample_paths:
            with Image.open(sample_paths[0]) as image:
                cls.sample_image = image.convert("RGB")
        else:
            # 提交包未包含完整数据集时，仍可验证模型输入输出链路。
            cls.sample_image = Image.new("RGB", (256, 256), color=(128, 128, 128))

    def test_real_model_prediction(self) -> None:
        result = self.classifier.predict(self.sample_image)
        self.assertEqual(len(result.class_names), 13)
        self.assertEqual(len(result.probabilities), 13)
        self.assertAlmostEqual(sum(result.probabilities), 1.0, places=5)
        self.assertGreaterEqual(result.top1_probability, 0.0)
        self.assertLessEqual(result.top1_probability, 1.0)
        self.assertEqual(len(result.top_k(3)), 3)

    def test_uploaded_image_reader(self) -> None:
        buffer = BytesIO()
        Image.new("RGB", (32, 24), color=(120, 120, 120)).save(buffer, format="PNG")
        buffer.seek(0)
        image = open_uploaded_image(buffer)
        self.assertEqual(image.size, (32, 24))
        self.assertEqual(image.mode, "RGB")

    def test_preprocessing_matches_training_baseline(self) -> None:
        baseline_transform = transforms.Compose(
            [
                transforms.Resize((self.classifier.image_size, self.classifier.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        expected = baseline_transform(self.sample_image)
        actual = self.classifier.transform(self.sample_image)
        self.assertTrue(torch.equal(expected, actual))

    def test_invalid_uploaded_image(self) -> None:
        with self.assertRaises(ValueError):
            open_uploaded_image(BytesIO(b"not an image"))


class LLMServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.top_predictions = [
            {"class_id": 0, "label": "不导电", "probability": 0.82},
            {"class_id": 1, "label": "擦花", "probability": 0.11},
            {"class_id": 2, "label": "桔皮", "probability": 0.04},
        ]

    @patch("llm_service.requests.post")
    def test_successful_api_call(self, post_mock: Mock) -> None:
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "choices": [{"message": {"content": "建议检查前处理和固化条件。"}}]
        }
        post_mock.return_value = response

        text = analyze_with_deepseek(
            self.top_predictions,
            "应该检查什么？",
            api_key="test-key",
            base_url="https://example.com",
            model="test-model",
        )

        self.assertEqual(text, "建议检查前处理和固化条件。")
        args, kwargs = post_mock.call_args
        self.assertEqual(args[0], "https://example.com/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["json"]["model"], "test-model")
        self.assertEqual(kwargs["json"]["messages"][0]["role"], "system")

    @patch("llm_service.requests.post")
    def test_rate_limit_error(self, post_mock: Mock) -> None:
        response = Mock()
        response.status_code = 429
        post_mock.return_value = response
        with self.assertRaisesRegex(LLMServiceError, "额度不足"):
            analyze_with_deepseek(self.top_predictions, "分析", api_key="test-key")

    @patch("llm_service.requests.post")
    def test_invalid_key_error(self, post_mock: Mock) -> None:
        response = Mock()
        response.status_code = 401
        post_mock.return_value = response
        with self.assertRaisesRegex(LLMServiceError, "无效或已过期"):
            analyze_with_deepseek(self.top_predictions, "分析", api_key="test-key")

    @patch("llm_service.requests.post")
    def test_server_error(self, post_mock: Mock) -> None:
        response = Mock()
        response.status_code = 503
        post_mock.return_value = response
        with self.assertRaisesRegex(LLMServiceError, "暂时不可用"):
            analyze_with_deepseek(self.top_predictions, "分析", api_key="test-key")

    @patch("llm_service.requests.post")
    def test_malformed_response(self, post_mock: Mock) -> None:
        response = Mock()
        response.status_code = 200
        response.json.return_value = {"unexpected": "structure"}
        post_mock.return_value = response
        with self.assertRaisesRegex(LLMServiceError, "无法解析"):
            analyze_with_deepseek(self.top_predictions, "分析", api_key="test-key")

    @patch("llm_service.requests.post")
    def test_empty_content(self, post_mock: Mock) -> None:
        response = Mock()
        response.status_code = 200
        response.json.return_value = {"choices": [{"message": {"content": "  "}}]}
        post_mock.return_value = response
        with self.assertRaisesRegex(LLMServiceError, "没有返回有效内容"):
            analyze_with_deepseek(self.top_predictions, "分析", api_key="test-key")

    @patch("llm_service.requests.post")
    def test_timeout_error(self, post_mock: Mock) -> None:
        post_mock.side_effect = requests.Timeout("timeout")
        with self.assertRaisesRegex(LLMServiceError, "超时"):
            analyze_with_deepseek(self.top_predictions, "分析", api_key="test-key")

    def test_missing_key(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(LLMServiceError, "未配置"):
                analyze_with_deepseek(self.top_predictions, "分析")

    def test_prompt_contains_predictions(self) -> None:
        messages = build_messages(self.top_predictions, "原因是什么")
        self.assertIn("不导电", messages[1]["content"])
        self.assertIn("原因是什么", messages[1]["content"])
        self.assertIn("不要重新给图片分类", messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
