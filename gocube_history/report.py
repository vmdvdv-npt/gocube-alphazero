"""Generate a standalone HTML report from saved metadata."""
from pathlib import Path

from .analysis import analyze
from .catalog import compact, write


def render(catalog: dict, output: Path, lineage: str, reference: str) -> dict:
    data = analyze(catalog, lineage, reference)
    directory = Path(__file__).parent
    template = (directory / "report.html").read_text(encoding="utf-8")
    script = (directory / "report.js").read_text(encoding="utf-8")
    encoded = compact(data).replace("<", "\\u003c")
    write(output, template.replace("{{DATA}}", encoded).replace("{{SCRIPT}}", script))
    return data
