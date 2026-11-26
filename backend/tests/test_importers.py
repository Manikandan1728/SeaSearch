"""
backend/tests/test_importers.py — Tests for JSONL, JSON, and CSV dataset importers.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from backend.app.ingestion.importers.csv_importer import CSVImporter
from backend.app.ingestion.importers.json_importer import JSONImporter
from backend.app.ingestion.importers.jsonl_importer import JSONLImporter
from backend.app.ingestion.schemas import SourceType


class TestJSONLImporter:
    def test_stream_valid_jsonl(self, tmp_path: Path) -> None:
        file_path = tmp_path / "messages.jsonl"
        records = [
            {"id": "1", "channel": "chan_a", "text": "First message in line", "date": "2024-01-01T10:00:00Z"},
            {"id": "2", "channel": "chan_a", "text": "Second message in line", "date": "2024-01-01T10:05:00Z"},
            {"id": "3", "channel": "chan_b", "text": "   ", "date": "2024-01-01T10:10:00Z"},  # Blank text should be skipped
        ]
        with open(file_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        importer = JSONLImporter(source_type=SourceType.SYNTHETIC, source_dataset="test_jsonl")
        items = list(importer.iter_records(file_path))
        assert len(items) == 2
        assert items[0].message_id == "1"
        assert items[1].message_id == "2"


class TestJSONImporter:
    def test_telegram_desktop_export_format(self, tmp_path: Path) -> None:
        file_path = tmp_path / "result.json"
        export_data = {
            "name": "Tech Announcements Channel",
            "type": "public_channel",
            "id": 1234567,
            "messages": [
                {
                    "id": 101,
                    "type": "message",
                    "date": "2024-02-01T14:30:00",
                    "text": "Registration is open for Hackathon 2024!",
                },
                {
                    "id": 102,
                    "type": "service",  # Service notification should be skipped
                    "action": "pin_message",
                    "text": "",
                },
                {
                    "id": 103,
                    "type": "message",
                    "date": "2024-02-01T15:00:00",
                    # List of rich text entities
                    "text": [
                        "Check out the portal at ",
                        {"type": "link", "text": "https://hackathon.org"},
                        " to submit your project.",
                    ],
                },
            ],
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f)

        importer = JSONImporter(source_type=SourceType.TELEGRAM_EXPORT, source_dataset="tg_export")
        items = list(importer.iter_records(file_path))
        assert len(items) == 2
        assert items[0].channel_title == "Tech Announcements Channel"
        assert "https://hackathon.org" in items[1].normalized_text


class TestCSVImporter:
    def test_stream_csv_file(self, tmp_path: Path) -> None:
        file_path = tmp_path / "data.csv"
        rows = [
            ["id", "channel_id", "text", "published_at", "category"],
            ["501", "chan_jobs", "Python backend role in Chennai", "2024-03-01T08:00:00Z", "jobs"],
            ["502", "chan_jobs", "Machine learning researcher required", "2024-03-01T08:30:00Z", "ai"],
        ]
        with open(file_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        importer = CSVImporter(source_type=SourceType.LICENSED_DATASET, source_dataset="csv_jobs")
        items = list(importer.iter_records(file_path))
        assert len(items) == 2
        assert items[0].message_id == "501"
        assert items[0].metadata.get("category") == "jobs"
