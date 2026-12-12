from run import *
arms = load_arms()
for be, te in [(2, 0), (4, 0), (6, 0), (0, -2), (0, -4), (0, 2), (4, -2)]:
    run(f"E03 adjust_ends base_ext={be} tip_ext={te}", lambda a, m, be=be, te=te: RF.adjust_ends(a["polyline"], be, te), arms)
