"""Code-path test for own track ids: id = arm index in the frame (deliberately bad tracker -> high idsw_own)."""


def process(frames, ctx):
    return [{'arms': f['polys'], 'ids': list(range(len(f['polys'])))} for f in frames]
