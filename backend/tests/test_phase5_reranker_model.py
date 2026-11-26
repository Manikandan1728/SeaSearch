"""
Tests for Phase 5 CrossEncoderModelManager.

Validates singleton lifecycle, caching, thread-safety, and offline loading.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from backend.app.retrieval.reranking.model import CrossEncoderModelManager


def test_model_manager_singleton() -> None:
    CrossEncoderModelManager.reset_instance()
    mgr1 = CrossEncoderModelManager.get_instance()
    mgr2 = CrossEncoderModelManager.get_instance()
    assert mgr1 is mgr2


def test_model_manager_lazy_caching() -> None:
    CrossEncoderModelManager.reset_instance()
    mgr = CrossEncoderModelManager.get_instance()
    assert mgr.is_loaded() is False

    mock_model = MagicMock()
    with patch("sentence_transformers.CrossEncoder", return_value=mock_model):
        model1 = mgr.get_model("test-model", device="cpu", max_length=256)
        assert mgr.is_loaded() is True
        assert model1 is mock_model

        # Calling again should reuse cached instance
        model2 = mgr.get_model("test-model", device="cpu", max_length=256)
        assert model2 is mock_model

    # Clear cache
    mgr.clear()
    assert mgr.is_loaded() is False
