"""Current best stage-1 fused network in the harness Predictor interface (see best/config.json and ../best.json).
Thin wrapper around ../code/predictor.py (same class, same config keys)."""
import importlib.util
from pathlib import Path
_p = Path(__file__).resolve().parents[1] / "code" / "predictor.py"
_spec = importlib.util.spec_from_file_location("stage1_fused_predictor", _p)
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
Predictor = _mod.Predictor
