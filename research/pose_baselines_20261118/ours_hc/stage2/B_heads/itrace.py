"""Instrumented copy of core_snapshot trace_arms_noodle_batch: same rollout, plus per-arm GRU state records.

Built by source patching of the snapshot function (the rollout code is unchanged, so arms are identical):
each emitted arm additionally carries
  h_first (128): hidden after step 0 (at the tip), h_last (128): hidden at the stop step, h_mean (128),
  p_last (4): state probabilities at the stop step, p_first (4), pb_max: max base-state prob over the walk,
  pl_max: max lost-state prob, pc_min: min continue prob.
"""
import inspect, sys, textwrap
from pathlib import Path
B = Path("$CAMPAIGN")
if str(B / "core_snapshot") not in sys.path: sys.path.insert(0, str(B / "core_snapshot"))
import deepstarnoodles.noodle_tracer as nt

_src = textwrap.dedent(inspect.getsource(nt.trace_arms_noodle_batch))
_rep = [
    ("def trace_arms_noodle_batch(", "def itrace_batch("),
    ("    hidden = model.initial_state(count, device=device)\n",
     "    hidden = model.initial_state(count, device=device)\n"
     "    h_first = torch.zeros_like(hidden); h_sum = torch.zeros_like(hidden); h_n = torch.zeros(count, device=device)\n"
     "    p_first = torch.zeros((count, 4), device=device); p_last = torch.zeros((count, 4), device=device)\n"
     "    pb_max = torch.zeros(count, device=device); pl_max = torch.zeros(count, device=device); pc_min = torch.ones(count, device=device)\n"),
    ("        hidden[live] = next_hidden\n",
     "        hidden[live] = next_hidden\n"
     "        if step_index == 0:\n"
     "            h_first[live] = next_hidden; p_first[live] = probabilities\n"
     "        h_sum[live] += next_hidden; h_n[live] += 1; p_last[live] = probabilities\n"
     "        pb_max[live] = torch.maximum(pb_max[live], probabilities[:, 2]); pl_max[live] = torch.maximum(pl_max[live], probabilities[:, 3])\n"
     "        pc_min[live] = torch.minimum(pc_min[live], probabilities[:, 1])\n"),
    ("    path_history_np = path_history.detach().cpu().numpy()\n",
     "    path_history_np = path_history.detach().cpu().numpy()\n"
     "    _x = dict(h_first=h_first.cpu().numpy(), h_last=hidden.cpu().numpy(), h_mean=(h_sum / h_n.clamp_min(1)[:, None]).cpu().numpy(),\n"
     "              p_first=p_first.cpu().numpy(), p_last=p_last.cpu().numpy(), pb_max=pb_max.cpu().numpy(), pl_max=pl_max.cpu().numpy(),\n"
     "              pc_min=pc_min.cpu().numpy())\n"),
    ("        outputs[image_index].append(arm)\n",
     "        for _k, _v in _x.items(): arm[_k] = _v[index].copy()\n"
     "        arm['raw_path'] = base_to_tip\n"
     "        outputs[image_index].append(arm)\n"),
]
for a, b in _rep:
    assert _src.count(a) == 1, a
    _src = _src.replace(a, b)
_ns = dict(vars(nt))
exec(compile(_src, "<itrace>", "exec"), _ns)
itrace_batch = _ns["itrace_batch"]
