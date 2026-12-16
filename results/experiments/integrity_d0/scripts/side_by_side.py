import json
S='/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/final_ours/edm2/sigmaN/'
F='/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/final_ours/edm2/'
fid={}
for l in open(S+'results.jsonl'):
    if l.strip():
        r=json.loads(l); fid[r['method']]=r
FB={json.loads(l)['method']:json.loads(l) for l in open(F+'results.jsonl') if l.strip()}
ho=json.load(open(S+'heldout/endpoints_ref.json'))
tags=['a0p002','a0p005','a0p01','a0p02','a0p06','a0p1']
print('| a_N | epi FID10k | epii FID10k | trained(ema) FID10k | epi J_ho | epii J_ho | trained ema J_ho | trained final J_ho | epi viol_last | trained test_mse |')
print('|---|---|---|---|---|---|---|---|---|---|')
for t in tags:
    c=json.load(open(S+f'controls/sigN_epi_{t}.json')); a=c['a'];B=c['B']
    tj=json.load(open(S+f'heldout/sigN_{t}_s125.json'))
    tc=json.load(open(S+f'controls/sigN_{t}_s125_ema.json'))
    print('| %g | %.4f | %.4f | %.4f | %.4e | %.4e | %.4e | %.4e | %+.2e | %.4f |'%(c['a'][-1],fid[f'ours_sigN_epi_{t}_val10k']['fid'],fid[f'ours_sigN_epii_{t}_val10k']['fid'],fid[f'ours_sigN_{t}_s125_ema_val10k']['fid'],ho[f'sigN_epi_{t}']['heldout_J_fp64mmd'],ho[f'sigN_epii_{t}']['heldout_J_fp64mmd'],tj[f'sigN_{t}_s125_ema']['heldout_J_fp64mmd'],tj[f'sigN_{t}_s125_final']['heldout_J_fp64mmd'],sum(B[-1])-(1-a[-1]/a[0]),tc['test_mse']))
s=json.load(open(F+'controls/finB_N4_s125_ema.json'))
print('source finB_N4_s125_ema: a_N=%.6f FID10k(val)=%.4f J_ho=%.4e test_mse=%.4f val_best=%.4e'%(s['a'][-1],FB['ours_finB_N4_s125_ema_val10k']['fid'],ho['finB_N4_s125_ema']['heldout_J_fp64mmd'],s['test_mse'],s['val_best']))
# which keys of epi equal source
c=json.load(open(S+'controls/sigN_epi_a0p01.json'));print('epi test_mse',c['test_mse'],'val_best',c['val_best'],'tau==source',c['tau']==s['tau'],'B==source',c['B']==s['B'],'a[:-1]==source',c['a'][:-1]==s['a'][:-1])
print('trained test_mse', json.load(open(S+'controls/sigN_a0p01_s125_ema.json'))['test_mse'])
