"""Best single checkpoint of the SSL-trunk hybrid (DINOv3 ConvNeXt + YOLO26s PAN + fused heads) in the harness Predictor
interface (see best/config.json). Thin wrapper around ../code/predictor.py (same class, same config keys)."""
import importlib.util
from pathlib import Path
_p = Path(__file__).resolve().parents[1] / "code" / "predictor.py"
_spec = importlib.util.spec_from_file_location("ssl_fused_predictor", _p)
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
Predictor = _mod.Predictor
