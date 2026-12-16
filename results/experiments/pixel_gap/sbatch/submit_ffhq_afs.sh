#!/bin/bash
# FFHQ AFS N4 (AFS closed most of the CIFAR / AFHQv2 N4 gap). Same sub() as submit_single.sh; FFHQ N4 measured ~50 min -> wall 1:15.
source <(sed -n '/^E=/,/^}/p' $(dirname $0)/submit_single.sh)
for s in 123 124 125; do sub ffhq afs 4 $s 01:15:00 "--steps $K --afs"; done
