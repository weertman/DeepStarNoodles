"""selftrain_tc fine-tuned H9 (score branch only) in the harness Predictor interface; thin wrapper around
ours_hc/fused/ssl/code/predictor.py (unchanged), same config keys as fused/ssl/best/config.json."""
import importlib.util
_p = "$CAMPAIGN/ours_hc/fused/ssl/code/predictor.py"
_spec = importlib.util.spec_from_file_location("ssl_fused_predictor", _p)
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
Predictor = _mod.Predictor
