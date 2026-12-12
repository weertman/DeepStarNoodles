import json, sys
f = sys.argv[1] if len(sys.argv) > 1 else 'sweep/sweep.jsonl'
for l in open(f):
    r = json.loads(l); c = r['cfg']; A = r['A']; s = r['sleepy_t04A']; fl = r['flip_i2']
    print(c['w'], c['theta'], c['z_miss'], int(c['add_d4']), c['m'], c.get('geom', 'h9')[:3],
          '| A %.4f %.4f R %.3f P %.3f dn %.3f ev %.2f dupb %.2f | sl %.3f %.2f av %.2f sm %.2f n %.1f | fl %.3f %.1f n %.1f' % (
              A['F1@8'], A['F1@4'], A['R@8'], A['P@8'], A['count_absdiff'], A['events_per100'], A['dup_blink_per100'],
              s['count_absdiff'], s['events_per100'], s['appear_per100'] + s['vanish_per100'], s['split_per100'] + s['merge_per100'],
              s['count_mean'], fl['count_absdiff'], fl['events_per100'], fl['count_mean']))
