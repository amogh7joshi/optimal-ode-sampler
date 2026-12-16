"""Official ADM evaluator (vendored openai/guided-diffusion evaluator.py) wrapper: activations from uint8 NHWC images."""
import os
import sys

ADM_DIR = os.path.abspath('sit_xl2/adm_eval')
sys.path.insert(0, f'{ADM_DIR}/vendor')

import numpy as np
import tensorflow.compat.v1 as tf
np.bool = bool  # evaluator.py (official, unmodified) uses the alias removed in numpy >= 1.24

import evaluator

evaluator.INCEPTION_V3_PATH = f'{ADM_DIR}/vendor/classify_image_graph_def.pb'


def make_evaluator():
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    return evaluator.Evaluator(tf.Session(config=config))


def adm_activations(ev, imgs, batch=64):
    """Returns (pool 2048, spatial 7*17*17=2023, softmax 1000) for uint8 NHWC images."""
    pool, spatial = ev.compute_activations(imgs[i:i + batch] for i in range(0, len(imgs), batch))
    probs = np.concatenate([ev.sess.run(ev.softmax, {ev.softmax_input: pool[i:i + 512]}) for i in range(0, len(pool), 512)])
    return pool, spatial, probs
