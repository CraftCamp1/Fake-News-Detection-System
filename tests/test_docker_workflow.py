from pathlib import Path


def test_ghcr_image_name_is_lowercased():
    workflow = Path(".github/workflows/docker-publish.yml").read_text()
    assert "tr '[:upper:]' '[:lower:]'" in workflow
    assert "github.repository_owner" not in workflow
    assert workflow.count("${{ steps.image.outputs.name }}") == 3
