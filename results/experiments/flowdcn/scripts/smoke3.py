"""control: Inception top-1 of FlowDCN vs SiT Euler-20 samples, classes 0..249 (checks the EMA mapping)"""
import os, sys
os.environ['SIT_GUIDANCE'] = 'g1375c4'
sys.path.insert(0, 'flowdcn/scripts')
sys.path.insert(0, 'sit_xl2/protocol_audit/scripts')
import numpy as np, torch
import flowdcn_common as fc
import sit_common as sc
from audit_common import inception_feats
torch.backends.cuda.matmul.allow_tf32 = True
noise, y = sc.make_pairs(20, 50000, balanced=True)
noise, y = noise[:250], y[:250]
vae = sc.load_vae()
def run(vel):
    x = noise.cuda(); yy = y.cuda()
    with torch.no_grad():
        for i in range(20):
            x = torch.cat([x[j:j+125] + 0.05 * vel(x[j:j+125], i / 20, yy[j:j+125]) for j in range(0, 250, 125)])
    imgs = sc.decode(vae, x.cpu())
    _, logits = inception_feats(imgs)
    p = logits.argmax(1)
    return {off: float((p - off == y.numpy()).mean()) for off in (0, 1)}, float(imgs.float().std())
net = fc.load_model()
print('flowdcn', run(lambda x, t, yy: fc.guided_velocity(net, x, t, yy)))
del net
sit = sc.load_model()
print('sit', run(lambda x, t, yy: sc.velocity(sit, x, t, yy)))
