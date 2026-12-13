"""Round 4: worker side of Predictor(workers=N): one single-thread Predictor per process."""
import os
_W = None


def init(kw):
    global _W
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    from predictor import Predictor
    _W = Predictor("cpu", **kw)


def predict_one(img):
    return _W.predict([img])[0]
