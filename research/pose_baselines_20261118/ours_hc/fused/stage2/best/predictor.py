"""Current best stage-2 fused network (single checkpoint) in the harness Predictor interface (see best/config.json).
Thin wrapper around ../code/predictor.py (same class, same config keys)."""
import importlib.util
from pathlib import Path
_p = Path(__file__).resolve().parents[1] / "code" / "predictor.py"
_spec = importlib.util.spec_from_file_location("stage2_fused_predictor", _p)
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
Predictor = _mod.Predictor
