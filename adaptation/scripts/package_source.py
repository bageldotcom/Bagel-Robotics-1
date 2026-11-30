"""Create a source-only client ZIP; exclude data, models, Git and environments."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
files = [
    root / name
    for name in (
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "requirements-gpu.txt",
        ".gitignore",
        "NOTICE",
    )
]
for folder in ("checks", "configs", "docs", "examples", "licenses", "src", "scripts"):
    files.extend(p for p in (root / folder).rglob("*") if p.is_file() and not p.is_symlink()
                 and "__pycache__" not in p.parts and p.suffix in {".py", ".json", ".md", ".txt", ".csv"}
                 and not any(part.endswith(".egg-info") for part in p.parts)
                 and not p.name.endswith(".local.json"))
destination = root / "dist/br1-task-adaptation-source.zip"
destination.parent.mkdir(exist_ok=True)
with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, "br1-task-adaptation/" + str(path.relative_to(root)))
print(destination)
