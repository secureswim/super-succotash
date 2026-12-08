"""Load the course lab from a local extraction of lab.zip."""
import importlib.util
from pathlib import Path
import sys


CHAT_TEMPLATE_DATE = "26 Jul 2024"


def load_lab(root):
    root = Path(root).resolve()
    sys.path.insert(0, str(root / "env"))
    import sqlkit

    path = root / "solutions" / "sql_env.py"
    spec = importlib.util.spec_from_file_location("campus_verifier", path)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    return sqlkit, verifier
