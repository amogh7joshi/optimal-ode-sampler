import sys
sys.path.insert(0, 'edm2_img512/vendor/edm2')
import pickle, dnnlib
import calculate_metrics as cm
from training import encoders
R = 'https://nvlabs-fi-cdn.nvidia.com/edm2'
urls = [f'{R}/posthoc-reconstructions/edm2-img512-s-2147483-0.025.pkl', f'{R}/posthoc-reconstructions/edm2-img512-xs-uncond-2147483-0.025.pkl',
        f'{R}/posthoc-reconstructions/edm2-img512-s-2147483-0.085.pkl', f'{R}/posthoc-reconstructions/edm2-img512-xs-uncond-2147483-0.085.pkl',
        f'{R}/dataset-refs/img512.pkl']
for u in urls:
    with dnnlib.util.open_url(u) as f:
        d = pickle.load(f)
    print(u, type(d), flush=True)
cm.InceptionV3Detector()
cm.DINOv2Detector()
import diffusers.utils.import_utils as iu
iu._xformers_available = False
encoders.StabilityVAEEncoder().init('cpu')
print('prefetch ok')
