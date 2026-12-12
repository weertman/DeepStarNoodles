export REF_CACHE=ref_units_final.pkl
$PY final.py --name chosen_online --kw '{"tau_lo":0.1,"r":5.0,"alpha":0.3,"tau_hi":0.31,"tau_keep":0.31,"tau_instant":0.4,"tau_birth":0.31,"min_hits":1,"max_age":2,"gate":16.0}' > logs/final_chosen_online.log 2>&1
$PY final.py --name chosen_offline --kw '{"tau_lo":0.1,"r":5.0,"alpha":0.3,"tau_hi":0.31,"tau_keep":0.31,"tau_instant":0.4,"tau_birth":0.31,"min_hits":1,"max_age":2,"gate":16.0,"offline":true}' > logs/final_chosen_offline.log 2>&1
$PY final.py --name purerule_online --kw '{"tau_lo":0.1,"r":5.0,"alpha":0.3,"tau_hi":0.31,"tau_keep":0.31,"tau_instant":0.4,"tau_birth":0.35,"min_hits":2,"max_age":0,"gate":12.0}' > logs/final_purerule.log 2>&1
$PY final.py --name ext_alpha0.1_online --kw '{"tau_lo":0.1,"r":5.0,"alpha":0.1,"tau_hi":0.31,"tau_keep":0.31,"tau_birth":0.31,"min_hits":1,"max_age":1,"gate":16.0}' > logs/final_ext_alpha0.1.log 2>&1
