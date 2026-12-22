"""Offline checks for the benchmark runner's alternate console output."""

import json
from types import SimpleNamespace

import pytest

from benchmark import run_benchmark as runner


@pytest.mark.parametrize(
    "label,real,hoax,satire",
    [
        (None, False, False, False),
        ("Real", True, False, True),
        ("Fake", False, True, False),
        ("Unknown", False, False, True),
    ],
)
def test_scoring_by_category(label, real, hoax, satire):
    assert runner.is_hit("real", label) is real
    assert runner.is_hit("hoax", label) is hoax
    assert runner.is_hit("satire", label) is satire


def test_markdown_format_preserves_output_files(monkeypatch, tmp_path, capsys):
    items = [
        {
            "id": "case|one\r\ncontinued",
            "category": "real",
            "expected": "Real",
            "text": "A fictional example.",
        },
    ]
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps(items[0]) + "\n", encoding="utf-8")
    output = tmp_path / "results.json"
    report = tmp_path / "report.md"
    monkeypatch.setattr(
        runner,
        "Settings",
        lambda **_: SimpleNamespace(
            web_enabled=False, enable_transformer=False, enable_legacy=False
        ),
    )
    verdict = SimpleNamespace(
        label="Real",
        confidence=80,
        method="fictional|stage\nname",
        reason="example",
        trail=[],
    )
    monkeypatch.setattr(
        runner, "Detector", lambda *_, **__: SimpleNamespace(analyze=lambda _: verdict)
    )
    args = [
        "--skip-web",
        "--dataset", str(dataset),
        "--output", str(output),
        "--report", str(report),
    ]

    assert runner.main(args) == 0
    console = capsys.readouterr()
    default_json = json.loads(output.read_text(encoding="utf-8"))
    assert "[01/1]" in console.out and "Summary" in console.out
    assert "real 1/1  hoax 0/0  satire 0/0  overall 1/1" in console.out
    assert "no answer (`None`) counts as a miss for every category" in report.read_text(
        encoding="utf-8"
    )
    assert report.read_text(encoding="utf-8").startswith("# Benchmark report:")

    assert runner.main([*args, "--format", "markdown"]) == 0
    markdown = capsys.readouterr()
    lines = markdown.out.splitlines()
    assert len(lines) == 3
    assert all(line.count("|") == 7 for line in lines)
    assert "case&#124;one continued" in lines[2]
    assert "fictional&#124;stage name" in lines[2]
    assert "[01/1]" in markdown.err
    assert default_json["results"] == json.loads(output.read_text(encoding="utf-8"))["results"]
    assert markdown.out.rstrip() in report.read_text(encoding="utf-8")


def test_report_tables_escape_multiline_values():
    results = [
        {
            "id": "sat|ire\nrow",
            "category": "satire",
            "expected": "Satire",
            "hits": {"transformer": False},
            "web": {"note": "none|line\nbreak"},
            "transformer": {"label": "Fake", "confidence": 90},
            "legacy": {},
            "pipeline": {"label": "Satire"},
        }
    ]
    payload = {
        "results": results,
        "summary": runner.summarize([]),
        "generated_at": "2026-01-01",
        "environment": "test",
        "dataset": "test.jsonl",
        "web_enabled": False,
        "confident_wrong": [
            {
                "id": "wrong|id\nline",
                "expected": "Real",
                "label": "Fake",
                "confidence": 100,
                "text_excerpt": "a|b\nc",
            }
        ],
    }

    lines = runner.build_report(payload).splitlines()

    assert "| wrong&#124;id line | Real | Fake | 100% | a&#124;b c |" in lines
    assert (
        "| sat&#124;ire row | - (none&#124;line break) | Fake (90%) | - | Satire |"
    ) in lines
