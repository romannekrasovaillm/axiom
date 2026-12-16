import json, os, statistics, sys, time, urllib.request
sys.path.insert(0, '/home/roman/jev-slm/packages/archspine-router/src')
from archspine_router.config import load_config, RouterConfig
from archspine_router.catalog import load_catalog
from archspine_router.log import RouteLogger
from archspine_router.model import make_model, ModelTimeout
from archspine_router.policy import RouterPolicy

from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
cfg=load_config(f'{ROOT}/configs/router.yaml', repo_root=ROOT)
catalog=load_catalog(repo_root=ROOT)
base_model=cfg.model_section()
client=make_model(base_model, repo_root=ROOT)
prompt='Наблюдение: Проверь ARCHITECTURE-SPINE.md на нарушения'
t0=time.time(); client.generate(prompt, candidates=['spine_lint','null'], max_new_tokens=32, timeout_ms=60000); warm=round((time.time()-t0)*1000,1)
# direct HTTP 100 sequential calls
lat=[]; errors=0; statuses={}
for i in range(100):
    t=time.time()
    try:
        r=client.generate(prompt, candidates=['spine_lint','null'], max_new_tokens=32, timeout_ms=5000)
        dt=(time.time()-t)*1000.0; lat.append(dt)
        statuses[r.logits_source]=statuses.get(r.logits_source,0)+1
    except Exception as e:
        errors+=1; print('ERR',i,type(e).__name__,str(e)[:120], flush=True)
        if errors>3: break
# real timeout: client timeout 50ms against real service (service computes ~0.6s)
t=time.time()
try:
    client.generate(prompt, candidates=['spine_lint','null'], max_new_tokens=32, timeout_ms=50)
    timeout_res={'raised': False}
except ModelTimeout as e:
    timeout_res={'raised': True, 'type': 'ModelTimeout', 'ms': round((time.time()-t)*1000,1), 'message': str(e)[:160]}
# policy with tiny timeout via temp config -> status unavailable
import tempfile, pathlib
with tempfile.TemporaryDirectory() as td:
    gate=pathlib.Path(td)/'gate.json'; gate.write_text(json.dumps({'passed':1}))
    hcfg=RouterConfig(path=None, repo_root=ROOT, mode='hybrid', model_path=cfg.model_path, model_sha256=cfg.model_sha256,
        axiom_path=cfg.axiom_path, axiom_commit=cfg.axiom_commit, timeout_ms=50, max_new_tokens=cfg.max_new_tokens,
        tokenizer_path=cfg.tokenizer_path, prefill=cfg.prefill, transport='http', endpoint=cfg.endpoint,
        calibration_path=cfg.calibration_path, gate_path=str(gate), log_path=cfg.log_path)
    policy=RouterPolicy(hcfg, catalog=catalog, model=make_model(hcfg.model_section(), repo_root=ROOT), logger=RouteLogger(None), repo_root=ROOT, gate_passed=True)
    t=time.time(); res=policy.route('Проверь ARCHITECTURE-SPINE.md на нарушения', log=False)
    policy_timeout={'status':res['status'],'source':res['source'],'abstain_reason':res.get('abstain_reason'),'ms':round((time.time()-t)*1000,1)}
# after timeout, service must still answer a normal call
t=time.time()
try:
    r=client.generate(prompt, candidates=['spine_lint','null'], max_new_tokens=32, timeout_ms=30000)
    after={'ok':True,'ms':round((time.time()-t)*1000,1),'text':r.text[:60]}
except Exception as e:
    after={'ok':False,'error':f'{type(e).__name__}: {e}'[:160]}
lat_sorted=sorted(lat)
def pct(p):
    if not lat_sorted: return 0.0
    return round(lat_sorted[max(0,min(len(lat_sorted)-1,int(round(p/100*(len(lat_sorted)-1)))))],1)
out={'n_requests':len(lat),'errors':errors,'warmup_ms':warm,'generation_ms':{'p50':pct(50),'p95':pct(95),'p99':pct(99),'max':round(lat_sorted[-1],1) if lat_sorted else 0,'mean':round(statistics.mean(lat),1) if lat else 0},
     'logits_sources':statuses,'real_timeout':timeout_res,'policy_timeout':policy_timeout,'after_timeout':after,'loadavg':list(os.getloadavg())}
pathlib.Path(f'{ROOT}/training/results/router_service_stability.json').write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n')
print(json.dumps(out,ensure_ascii=False))
