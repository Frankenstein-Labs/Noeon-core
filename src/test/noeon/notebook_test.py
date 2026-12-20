import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK = REPO_ROOT / "notebooks" / "noeon_engineer_colab_t4.ipynb"


def test_notebook_is_valid_json_and_code_cells_compile():
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    code_cells = [cell for cell in payload["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for index, cell in enumerate(code_cells):
        source = "".join(cell["source"])
        compile(source, f"notebook-cell-{index}", "exec")


def test_notebook_does_not_start_training():
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell["source"]) for cell in payload["cells"])
    assert "Training not started" in source
    assert "--execute" in source
    assert "measured_on_t4" in source
