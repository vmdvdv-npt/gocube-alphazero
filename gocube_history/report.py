"""Generate a standalone HTML report from saved metadata."""
from pathlib import Path

from .analysis import analyze
from .benchmarks import DATA_DIR, load_external, with_history
from .catalog import compact, write


def render(catalog: dict, output: Path, lineage: str, reference: str, *, benchmarks: Path = DATA_DIR) -> dict:
    data = analyze(catalog, lineage, reference)
    data["benchmarks"] = with_history(data, load_external(benchmarks))
    directory = Path(__file__).parent
    template = (directory / "report.html").read_text(encoding="utf-8")
    script = "\n".join((directory / name).read_text(encoding="utf-8")
                       for name in ("report.js", "benchmarks.js"))
    encoded = compact(data).replace("<", "\\u003c")
    write(output, template.replace("{{DATA}}", encoded).replace("{{SCRIPT}}", script))
    return data
