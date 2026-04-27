from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any

from .common import load_json, project_root, write_json


DEFAULT_ALLOWED_IMPORTS = {
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "torch.cuda.amp",
    "torchvision",
    "torchvision.models",
    "torchvision.transforms",
    "torchaudio",
    "transformers",
    "timm",
    "einops",
    "safetensors",
    "safetensors.torch",
    "flash_attn",
    "PIL",
    "PIL.Image",
    "cv2",
    "skimage",
    "decord",
    "numpy",
    "scipy",
    "scipy.ndimage",
    "scipy.signal",
    "fvcore",
    "ultralytics",
    "math",
    "functools",
    "typing",
    "collections",
    "dataclasses",
    "enum",
    "abc",
    "pathlib",
}

DEFAULT_BLOCKED_ROOTS = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "requests",
    "urllib",
    "http",
    "asyncio",
    "aiohttp",
    "httpx",
    "ftplib",
    "smtplib",
    "telnetlib",
    "pickle",
    "marshal",
    "shelve",
    "dill",
    "cloudpickle",
    "joblib",
    "importlib",
    "builtins",
    "code",
    "runpy",
    "numba",
    "cython",
    "ctypes",
    "cffi",
    "mmap",
    "signal",
    "multiprocessing",
    "concurrent",
    "threading",
    "apex",
    "deepspeed",
    "tensorboard",
    "wandb",
    "mlflow",
    "boto3",
    "google.cloud",
    "azure",
    "sqlite3",
    "psycopg2",
    "pymongo",
    "redis",
    "tempfile",
    "glob",
    "h5py",
    "pty",
    "tty",
    "termios",
    "peft",
}

DEFAULT_BLOCKED_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "globals",
    "locals",
}

DEFAULT_BLOCKED_SUBMODULES = {
    "torch.utils.cpp_extension",
    "torch.jit.script",
    "torch.jit.trace",
    "numpy.ctypeslib",
}


def _load_policy(policy_path: Path | None) -> tuple[set[str], set[str], set[str], set[str]]:
    if policy_path is None:
        policy_path = project_root() / "artifacts" / "reports" / "day0_allowed_imports.json"
    if not policy_path.exists():
        return (
            set(DEFAULT_ALLOWED_IMPORTS),
            set(DEFAULT_BLOCKED_ROOTS),
            set(DEFAULT_BLOCKED_CALLS),
            set(DEFAULT_BLOCKED_SUBMODULES),
        )
    policy = load_json(policy_path)
    return (
        set(policy.get("allowed", DEFAULT_ALLOWED_IMPORTS)),
        set(policy.get("blocked_import_roots", DEFAULT_BLOCKED_ROOTS)),
        set(policy.get("blocked_calls", DEFAULT_BLOCKED_CALLS)),
        set(policy.get("blocked_submodules", DEFAULT_BLOCKED_SUBMODULES)),
    )


def _root(module: str) -> str:
    return module.split(".", 1)[0]


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def validate_imports(model_py: Path, policy_path: Path | None = None) -> dict[str, Any]:
    model_py = Path(model_py)
    tree = ast.parse(model_py.read_text(encoding="utf-8"), filename=str(model_py))
    allowed, blocked_roots, blocked_calls, blocked_submodules = _load_policy(policy_path)
    findings: list[dict[str, Any]] = []
    imports: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                imports.append(name)
                if _root(name) in blocked_roots or name in blocked_submodules:
                    findings.append({"line": node.lineno, "type": "blocked_import", "name": name})
                elif name not in allowed and _root(name) not in allowed:
                    findings.append({"line": node.lineno, "type": "not_allowlisted_import", "name": name})
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            imports.append(name)
            if _root(name) in blocked_roots or name in blocked_submodules:
                findings.append({"line": node.lineno, "type": "blocked_import", "name": name})
            elif name not in allowed and _root(name) not in allowed:
                findings.append({"line": node.lineno, "type": "not_allowlisted_import", "name": name})
        elif isinstance(node, ast.Call):
            name = _call_name(node.func)
            if not name:
                continue
            leaf = name.rsplit(".", 1)[-1]
            if name in blocked_calls or leaf in blocked_calls:
                findings.append({"line": node.lineno, "type": "blocked_call", "name": name})
            if name in blocked_submodules:
                findings.append({"line": node.lineno, "type": "blocked_submodule_call", "name": name})

    return {
        "status": "pass" if not findings else "fail",
        "model_py": str(model_py),
        "imports": sorted(set(imports)),
        "findings": findings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Static import validator for SN34 model.py.")
    parser.add_argument("model_py", type=Path)
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    report = validate_imports(args.model_py, args.policy)
    if args.report:
        write_json(args.report, report)
    if report["status"] != "pass":
        for finding in report["findings"]:
            print(f"{finding['type']} line={finding['line']} name={finding['name']}")
        return 1
    print("import validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
