"""Identity post-processor: returns the base model's per-frame arms unchanged (harness self-test: must equal the ref)."""


def process(frames, ctx):
    return [f['polys'] for f in frames]
