"""Local model settings and independent, atomic release histories."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

DEFAULT = "allenai/OLMoE-1B-7B-0125-Instruct"


def home():
    return Path(os.environ.get("GPTIN_HOME", "~/.gptin")).expanduser().resolve()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(uuid4().hex + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


def settings():
    path = home() / "settings.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def folder(model):
    return home() / "models" / hashlib.sha256(model.encode()).hexdigest()[:20]


def state(root):
    path = root / "state.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {"history": []}


def active_model(default=DEFAULT):
    model = settings().get("model", default)
    history = state(folder(model))["history"]
    return history[-1]["model"] if history else model
