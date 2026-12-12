export const meta = {
  name: 'pose-baseline-hillclimb',
  description: 'Hill-climb six existing pose/arm-tracing approaches on validation against DeepStarNoodles, then freeze each',
  phases: [
    { title: 'Hill-climb', detail: 'one agent per method per round; up to 6 rounds; validation only' },
    { title: 'Freeze', detail: 'package best version per method behind the common predictor interface' },
  ],
}

const B = '$CAMPAIGN'
const MAX_ROUNDS = 6
const MIN_ROUNDS = 3

const METHODS = [
  { key: 'yolo_pose', slot: 'pose-a', title: 'Ultralytics YOLO26 pose, each arm an object with K keypoints',
    guide: `Ultralytics YOLO pose (YOLO26-pose; ultralytics 8.4.x, same family as our detector). Encode each annotated arm as one object: a bounding box around the arm and K keypoints evenly spaced along it from base to tip (resample arms_raw by arc length), all visible. One class. Use flip_idx = identity (keypoint order along an arm does not change under flips). Things worth climbing: K (e.g. 6 to 17), model size (n/s/m/l), imgsz (512, 640, 768, upsampled), epochs, pose/kobj loss weights, augmentation (mosaic, rotation is natural here, scale), confidence and NMS/end2end settings, max detections (up to 28+ arms), training-time grey-out of the ignore polygons, post-processing (drop keypoints with low confidence, fit a smoothing spline, remove duplicate arms by Chamfer). Arms radiating from one disc have heavily overlapping boxes: watch the NMS IoU; oriented boxes are not available for pose, so consider tighter boxes or settings that keep overlapping boxes.` },
  { key: 'keypoint_rcnn', slot: 'pose-a', title: 'Top-down Keypoint R-CNN (torchvision) or MMPose, each arm an instance with K keypoints',
    guide: `A standard two-stage top-down keypoint model: torchvision keypointrcnn_resnet50_fpn (COCO-pretrained) is the default; MMPose (e.g. RTMDet + RTMPose, or a top-down HRNet with arm boxes) is an acceptable alternative if you think it is stronger. Each annotated arm is one instance with a box and K keypoints along it from base to tip. Climb K, input size (the model rescales; try min_size 512 to 1024), anchor sizes/aspect ratios for long thin arms, RPN/ROI settings (detections per image >= 30, NMS thresholds), keypoint heatmap resolution, training length and LR schedule, augmentation (flips with identity keypoint permutation, rotations), post-processing as for the other keypoint methods.` },
  { key: 'sleap', slot: 'pose-b', title: 'SLEAP (bottom-up and/or top-down), each arm an instance with a K-node chain skeleton',
    guide: `SLEAP, the multi-animal pose tool most behaviour labs would reach for. Use sleap-nn (the PyTorch backend, current) or SLEAP 1.4/1.5 (TensorFlow) if sleap-nn is not workable; record which. Build a SLEAP labels file (.slp/.pkg.slp) programmatically: skeleton = chain of K nodes base->tip, every arm an instance (untracked, no identities). Try the bottom-up model (confidence maps + part affinity fields) first; also try top-down (centroid/anchor on the middle node, then centered-instance) since arms are separable instances. Climb K, backbone (UNet filters/stride, or pretrained ConvNeXt/SwinT backbones if available), input scaling, PAF settings, max instances, peak thresholds, augmentation (rotation is natural), epochs, and post-processing. SLEAP's grouping of nodes into instances is the crux for many radiating similar arms; look at failure cases.` },
  { key: 'dlc', slot: 'pose-c', title: 'DeepLabCut 3 (PyTorch) multi-animal, each arm an individual with K bodyparts',
    guide: `DeepLabCut 3.x with the PyTorch engine, multi-animal mode. Bodyparts = K points along an arm base->tip; individuals = arm slots (as many as the most arms in train, about 28), identity off (arms are interchangeable). Create the project and CollectedData_<scorer>.h5 programmatically from train.jsonl, create the training dataset with your own train/val assignment (train = train split; evaluate with our scorer on val only). Try the bottom-up models with part affinity fields (e.g. resnet_50 / dlcrnet / hrnet with PAF) and a top-down or BUCTD/CTD variant if available in your DLC version. Climb K, network, image scale, epochs, augmentation (rotation), the assembly settings (PAF graph, min number of parts per individual, score thresholds), and post-processing. Note which DLC version and model you used.` },
  { key: 'armseg', slot: 'pose-c', title: 'Arm instance segmentation (YOLO26-seg or Mask R-CNN) + centreline extraction',
    guide: `Treat each arm as an instance mask, then turn each predicted mask into a centreline. Training masks: buffer each arms_raw polyline to an arm-shaped band (choose the width, e.g. tapered from base to tip, or a fixed width tuned on val; the arm support in our maps is about 8 px wide but real arm widths vary with animal size), clipped where arms meet at the disc. Model: Ultralytics YOLO26-seg (n..l) or torchvision/detectron2 Mask R-CNN; climb whichever is stronger. Centreline per mask: skeletonize, take the longest geodesic path, smooth/resample; orient base->tip toward the animal centre (centroid of all arm masks) if you need direction. Climb band width, model size, imgsz, mask resolution (retina_masks), conf/NMS, overlap handling, skeleton pruning.` },
  { key: 'classical', slot: 'local CPU', title: 'Classical image processing (no deep learning): segment the star, skeletonize, split into arms',
    guide: `No neural networks. A classical pipeline: segment the central star (colour/texture thresholds in Lab/HSV, Otsu, GMM/k-means, GrabCut seeded at the crop centre, or a pixel classifier on hand-crafted features such as a random forest over filter banks, ilastik-style, trained on train masks rasterised from arms_raw), clean up morphologically, keep the component at the centre, skeletonize, build the skeleton graph, prune spurs, and decompose it into arms from the disc outward (one polyline per branch from the disc boundary to a tip). Climb thresholds and features on train/val. Runs on the local CPU with at most 16 threads; there is no pod. Use your own venv at $B/methods/classical/venv if you need packages (scikit-image, scikit-learn, opencv-python-headless).` },
]

const ROUND_SCHEMA = {
  type: 'object',
  properties: {
    status: { type: 'string', enum: ['improving', 'plateau', 'blocked'] },
    best_exp_id: { type: 'string' },
    best_val: { type: 'object', properties: { precision: { type: 'number' }, recall: { type: 'number' }, f1: { type: 'number' }, group_macro_f1: { type: 'number' } }, required: ['f1'] },
    experiments_this_round: { type: 'array', items: { type: 'object', properties: { exp_id: { type: 'string' }, description: { type: 'string' }, val_f1: { type: 'number' } }, required: ['exp_id', 'description'] } },
    gpu_hours_total: { type: 'number' },
    next_ideas: { type: 'string' },
    summary: { type: 'string' },
  },
  required: ['status', 'best_val', 'experiments_this_round', 'summary'],
}

const FREEZE_SCHEMA = {
  type: 'object',
  properties: {
    ok: { type: 'boolean' },
    best_exp_id: { type: 'string' },
    val_reproduced: { type: 'object', properties: { precision: { type: 'number' }, recall: { type: 'number' }, f1: { type: 'number' }, group_macro_f1: { type: 'number' } }, required: ['f1'] },
    predictor_path: { type: 'string' },
    config_path: { type: 'string' },
    setup_env_path: { type: 'string' },
    weights_pod_path: { type: 'string' },
    weights_local_path: { type: 'string' },
    prelim_timing: { type: 'string' },
    gpu_hours_total: { type: 'number' },
    experiments_total: { type: 'integer' },
    caveats: { type: 'string' },
  },
  required: ['ok', 'val_reproduced', 'predictor_path', 'caveats'],
}

function roundPrompt(m, r, history) {
  return `You are hill-climbing one baseline method in a fair comparison against the DeepStarNoodles arm tracer. This is round ${r} of at most ${MAX_ROUNDS} for method "${m.key}".

Method: ${m.title}
Where: ${m.slot === 'local CPU' ? 'the local CPU (no pod)' : 'pod ' + m.slot + ' (via ' + B + '/harness/pod ' + m.slot + ' ...)'}
Method guidance: ${m.guide}

FIRST read ${B}/harness/BRIEF.md completely (data format, scoring, pods, rules, state files), then your own state: ${B}/methods/${m.key}/LEDGER.md, results.jsonl, best.json (absent in round 1).
Summary of your previous rounds from the orchestrator: ${history || '(none: this is round 1)'}

This round:
- ${r === 1 ? 'Install the tool in its own environment, convert the training data, get a first end-to-end result on val (train -> predict -> harness/score.py). A small first run is fine; then start a proper one.' : 'Continue from your ledger: collect any results still running, then run the experiments most likely to raise val F1. Prefer changes with a clear hypothesis; read failure cases (look at a few val predictions vs arms_gt) before guessing.'}
- Budget for this round: about 3.5 hours of wall-clock time (check with \`date\`), and the GPU on your pod is shared as the brief says. Long training runs in tmux on the pod; poll at most every ~9 minutes with terse output. If a run will not finish in this round, leave it running in tmux, note it in the ledger, and the next round collects it.
- Score every finished experiment with harness/score.py on val and append it to results.jsonl; update LEDGER.md and best.json.
- Keep code in ${B}/methods/${m.key}/code/ (source of truth), synced to the pod.
- Report status "plateau" only if your last two rounds raised best val F1 by less than 0.005 and you believe further tuning will not help; "blocked" only if the tool cannot be made to work at all (explain why in summary). Otherwise "improving".
- Obey the rules in the brief: no test data, nothing from our models, no pod creation, no local GPU, stay inside your own folders.

Return the structured result: status, best_exp_id, best_val (precision, recall, f1, group_macro_f1), experiments_this_round, gpu_hours_total so far, next_ideas, summary (3 to 6 sentences: what you tried, what you learned, what is running).`
}

function freezePrompt(m, history) {
  return `Freeze the best version of baseline method "${m.key}" (${m.title}) for the final comparison against the DeepStarNoodles arm tracer. Where: ${m.slot === 'local CPU' ? 'the local CPU' : 'pod ' + m.slot}.

Read ${B}/harness/BRIEF.md, then ${B}/methods/${m.key}/LEDGER.md, results.jsonl, best.json. Orchestrator history: ${history}
First stop any experiment of yours still running in tmux (record it in the ledger as not finished).

Produce in ${B}/methods/${m.key}/final/ (and the same on the pod under /workspace/pb/methods/${m.key}/final/):
1. predictor.py implementing the common interface of harness/run_predictor.py (class Predictor(device, **config), predict(list of uint8 512x512 RGB) -> per image list of N x 2 polylines). All preprocessing, network and post-processing inside predict(). Batch internally where the tool allows; it will be timed at batch sizes 1, 4, 8, 16, 32.
2. config.json for it (paths on the pod relative to /workspace/pb or absolute under /workspace/pb/methods/${m.key}/).
3. setup_env.sh: recreates the exact environment on a fresh RunPod pytorch pod (CUDA 12.8 base image) into /workspace/pb/methods/${m.key}/venv with pinned versions, so it can be timed on another pod.
4. README.md: the method in plain words, the best experiment and its settings, val metrics, total experiments tried, total GPU hours, known failure modes.
5. Copy the weights to ${B}/methods/${m.key}/final/weights/ locally (via harness/pod --get) unless larger than 3 GB (then say so).
Verify: run harness/run_predictor.py with the final predictor on data/val.jsonl, score with harness/score.py; it must reproduce best.json's val F1 within 0.003 (explain any gap). Then a preliminary timing: run_predictor.py --bench --batch-sizes 1,8,32 --bench-out final/prelim_timing.json on the pod's GPU (note GPU sharing during the measurement). Do not touch the test split.

Return the structured result.`
}

phase('Hill-climb')
const results = await parallel(METHODS.map(m => async () => {
  const notes = []
  let last = null
  for (let r = 1; r <= MAX_ROUNDS; r++) {
    const res = await agent(roundPrompt(m, r, notes.join(' | ')), { label: `${m.key} r${r}`, phase: 'Hill-climb', schema: ROUND_SCHEMA })
    if (!res) { notes.push(`round ${r}: agent failed`); continue }
    last = res
    notes.push(`round ${r}: best ${res.best_exp_id || '?'} val F1 ${res.best_val && res.best_val.f1}; ${res.summary}`)
    log(`${m.key} round ${r}: ${res.status}, best val F1 ${res.best_val && res.best_val.f1}`)
    if (res.status === 'blocked') break
    if (res.status === 'plateau' && r >= MIN_ROUNDS) break
  }
  const frozen = await agent(freezePrompt(m, notes.join(' | ')), { label: `${m.key} freeze`, phase: 'Freeze', schema: FREEZE_SCHEMA })
  return { key: m.key, last_round: last, frozen, history: notes }
}))
return results.filter(Boolean)
