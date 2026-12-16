#!/bin/bash
# one-time patching of vendored B2 repos (login node)
E=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar; V=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/vendor/b2; CK=/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/ckpt
for r in LD3 BezierFlow; do
  sed -i -e '/InceptionV3/d' -e '/fid_model/d' -e '/block_idx/d' -e "s#DETECTOR_URL = \".*\"#DETECTOR_URL = \"$CK/inception-2015-12-05.pkl\"#" $V/$r/compute_fid.py
  sed -i -e "s#^ckp_path:.*#ckp_path: $CK/edm-cifar10-32x32-uncond-vp.pkl#" -e "s#^ref_path:.*#ref_path: $CK/cifar10-32x32.npz#" $V/$r/configs/cifar10*.yml
done
mkdir -p $V/GAS/pretrained/edm && ln -sf $CK/edm-cifar10-32x32-uncond-vp.pkl $V/GAS/pretrained/edm/
sed "s#detector_url = .*#detector_url = '$CK/inception-2015-12-05.pkl'#" $V/edm/fid.py > $E/scripts/fid_local.py
