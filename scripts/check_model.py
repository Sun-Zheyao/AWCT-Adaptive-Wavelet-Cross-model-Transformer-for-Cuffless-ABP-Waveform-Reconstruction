"""Numerical smoke check using definitions read directly from the original notebooks."""
import argparse
import ast
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from verify_sources import ROOT, verify_sources


def definitions(notebook, index, namespace):
    tree = ast.parse(''.join(notebook['cells'][index]['source']))
    tree.body = [node for node in tree.body if isinstance(node,(ast.FunctionDef, ast.ClassDef))]
    exec(compile(tree, f'original_notebook_cell_{index}', 'exec'), namespace)


def check(checkpoint=None):
    verify_sources()
    main=json.loads((ROOT/'notebooks/01_main_experiment.ipynb').read_text(encoding='utf-8'))
    robust=json.loads((ROOT/'notebooks/02_robustness_interpretability.ipynb').read_text(encoding='utf-8'))
    ns=dict(globals()); ns['SEED']=2026
    for i in [1,6,7,8]:
        definitions(main,i,ns)
    cfg=ns['Config'](); ns['CFG']=cfg
    torch.set_num_threads(2); torch.manual_seed(2026)
    model=ns['AWCTABPInitial'](signal_len=250,wavelet_candidates=cfg.wavelet_candidates,
        wavelet_levels=cfg.wavelet_levels,d_model=cfg.d_model,n_heads=cfg.n_heads,
        dropout=cfg.dropout,temporal_layers=cfg.temporal_layers,scale_layers=cfg.scale_layers,
        patch_size=cfg.patch_size,patch_stride=cfg.patch_stride,decoder_channels=cfg.decoder_channels)
    if checkpoint:
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model_state'],strict=True)
    model.eval(); prediction,aux=model(torch.randn(2,2,250),return_aux=True)
    loss,_=ns['AWCTClinicalLoss'](5)(prediction,torch.randn(2,1,250),aux)
    loss.backward()
    assert prediction.shape==(2,1,250) and torch.isfinite(prediction).all() and torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert torch.allclose(aux['ppg_wavelet_weights'].sum(-1),torch.ones(2),atol=1e-6)
    definitions(robust,3,ns)
    a=np.linspace(-1,1,250,dtype=np.float32); b=a[::-1].copy()
    condition={'kind':'snr_noise','mode':'ppg','snr_db':6}
    a1,b1=ns['corrupt_pair'](a,b,condition,'sample');a2,b2=ns['corrupt_pair'](a,b,condition,'sample')
    assert np.array_equal(a1,a2) and np.array_equal(b1,b2) and np.array_equal(b1,b)
    print('PASS: original model forward/backward, finite gradients, wavelet mixture and deterministic corruption.')
    if checkpoint:
        print('PASS: supplied checkpoint matches all model parameters strictly.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path)
    check(parser.parse_args().checkpoint)
