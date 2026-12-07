"""Bounded CPU inspection of an approved portable evaluation image."""
import json
import os
from pathlib import Path
import subprocess


def main():
    roots = (Path("/opt/tabular-eval/runtime"), Path("/opt/tabnova-venv"))
    interpreters = set()
    for root in roots:
        if (root / "bin/python").exists():
            interpreters.add(str(root / "bin/python"))
        if root.exists():
            interpreters.update(str(p) for p in root.glob("*/bin/python"))
            registry = root / "registry.json"
            if registry.exists():
                for entry in json.loads(registry.read_text()).values():
                    if isinstance(entry, dict) and isinstance(entry.get("python"), str):
                        interpreters.add(entry["python"])
    source = '''import importlib.metadata as m, json, sys
packages = ("torch", "numpy", "pandas", "scipy", "scikit-learn", "causilo", "tabpfn", "catboost", "safetensors", "huggingface-hub", "data-foundry")
versions = {}
for package in packages:
    try: versions[package] = m.version(package)
    except m.PackageNotFoundError: versions[package] = None
print(json.dumps({"python": sys.executable, "versions": versions}))
'''
    results = []
    for interpreter in sorted(interpreters):
        if not Path(interpreter).exists():
            results.append({"interpreter": interpreter, "status": "missing-declared-interpreter"})
            continue
        process = subprocess.run([interpreter, "-I", "-c", source], capture_output=True, text=True, timeout=20)
        results.append({"interpreter": interpreter, "exit_code": process.returncode,
                        "stdout": process.stdout, "stderr": process.stderr})
    output = Path(os.environ.get("NUMS_RESULT_DIR", "/results"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "runtime-probe.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
