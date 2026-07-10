#!/usr/bin/env python3
"""End-to-end experiment runner for the tiny-transformer THEORY-INIT study.

Phases:
    train    — for each (init_scheme, seed): build model, init, train,
               save checkpoint + diagnostics
    analyze  — for each within-scheme pair: compute init/trained
               distance, naive barrier, head-permutation barrier,
               identity matching rate, copy/induction/prev-token
               diagnostic deltas
    figures  — generate the 4-panel summary figure

Usage:
    python run_experiment.py train --config configs/base.yaml
    python run_experiment.py analyze --config configs/base.yaml
    python run_experiment.py figures --config configs/base.yaml

A single command runs all three:
    python run_experiment.py all --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from src.data import DataConfig, make_dataset, make_vocab, induction_position_mask
from src.model import ModelConfig, build_model
from src.init_schemes import init_model, HeadTheoryConfig
from src.train import TrainConfig, train_model, evaluate
from src.lmc import (
    model_to_pdict, pdict_to_model, pdict_diff_l2, pdict_interpolate,
    apply_head_perm, find_head_perms, identity_match_rate, loss_at,
    barrier_curve,
)
from src.circuit_diagnostics import compute_all_diagnostics, DiagnosticOutput

logger = logging.getLogger(__name__)


# =====================================================================
# Reproducibility helpers
# =====================================================================

def setup_determinism(seed: int):
    """Enable deterministic algorithms; cudnn benchmark off."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as e:
        logger.warning("use_deterministic_algorithms not fully enforceable: %s", e)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_thread_limits(max_threads: int = 8):
    os.environ.setdefault('OMP_NUM_THREADS', str(max_threads))
    os.environ.setdefault('MKL_NUM_THREADS', str(max_threads))
    torch.set_num_threads(max_threads)


def env_snapshot() -> dict:
    """Capture a small environment snapshot for traceability."""
    snap = {
        'platform': platform.platform(),
        'hostname': socket.gethostname(),
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count(),
        'numpy': np.__version__,
        'env': {k: v for k, v in os.environ.items()
                if k.startswith(('OMP_', 'MKL_', 'CUDA_', 'CUBLAS_', 'PYTHONHASHSEED'))},
    }
    try:
        sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                      cwd=str(SCRIPT_DIR), stderr=subprocess.DEVNULL).decode().strip()
        snap['git_sha'] = sha
    except Exception:
        snap['git_sha'] = None
    return snap


def setup_logger(out_dir: Path, level: str = 'INFO'):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "experiment.log"
    fmt = '%(asctime)s | %(levelname)s | %(name)s | %(message)s'
    fh = logging.FileHandler(log_path, mode='a')
    fh.setFormatter(logging.Formatter(fmt))
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter(fmt))
    root = logging.getLogger()
    # remove any pre-existing handlers (e.g. when re-running in same process)
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(fh); root.addHandler(sh)
    root.setLevel(getattr(logging, level.upper()))


# =====================================================================
# Config helpers
# =====================================================================

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def init_scheme_to_args(scheme_name: str, cfg: dict) -> tuple[str, dict]:
    """Translate experiment-level scheme name into (kind, kwargs)."""
    if scheme_name == 'random':
        return ('random', {})
    if scheme_name == 'identity':
        return ('identity', {})
    if scheme_name == 'head_theory_strong':
        ht = HeadTheoryConfig(
            epsilon=cfg['head_theory_strong']['epsilon'],
            pad_sigma=cfg['head_theory']['pad_sigma'],
            use_mlp_random=cfg['head_theory']['use_mlp_random'],
            head_strength=cfg['head_theory_strong']['head_strength'],
            role_assignment='standard',
        )
        return ('head_theory', {'head_theory': ht})
    if scheme_name == 'head_theory_moderate':
        ht = HeadTheoryConfig(
            epsilon=cfg['head_theory_moderate']['epsilon'],
            pad_sigma=cfg['head_theory']['pad_sigma'],
            use_mlp_random=cfg['head_theory']['use_mlp_random'],
            head_strength=cfg['head_theory_moderate']['head_strength'],
            role_assignment='standard',
        )
        return ('head_theory', {'head_theory': ht})
    if scheme_name == 'head_theory_scrambled':
        ht_src = cfg.get('head_theory_strong', {})
        ht = HeadTheoryConfig(
            epsilon=ht_src.get('epsilon', 0.05),
            pad_sigma=cfg['head_theory']['pad_sigma'],
            use_mlp_random=cfg['head_theory']['use_mlp_random'],
            head_strength=ht_src.get('head_strength', 1.0),
            role_assignment='scrambled',
        )
        return ('head_theory_scrambled', {'head_theory': ht})
    raise ValueError(scheme_name)


# =====================================================================
# Phase 1 — train
# =====================================================================

def cmd_train(cfg: dict, args):
    out_root = SCRIPT_DIR / cfg['out_root']
    ckpt_root = SCRIPT_DIR / cfg['ckpt_root']
    out_dir = out_root / cfg['experiment_name']
    ckpt_dir = ckpt_root / cfg['experiment_name']
    out_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(SCRIPT_DIR / cfg['log_root'] / cfg['experiment_name'],
                 cfg.get('log_level', 'INFO'))
    logger.info("== TRAIN PHASE: %s ==", cfg['experiment_name'])
    logger.info("env: %s", json.dumps(env_snapshot(), default=str, indent=2)[:1000])
    setup_thread_limits(args.max_threads)
    if cfg.get('deterministic', True):
        setup_determinism(0)

    device = torch.device(cfg['device'] if torch.cuda.is_available() else 'cpu')
    logger.info("device=%s", device)

    # Build dataset (shared across all init schemes/seeds).
    dcfg = DataConfig(
        vocab_size=cfg['data']['vocab_size'],
        seq_len=cfg['data']['seq_len'],
        n_triggers=cfg['data']['n_triggers'],
        trigger_rate=cfg['data']['trigger_rate'],
        bigram_temp=cfg['data']['bigram_temp'],
        induction_strength=cfg['data']['induction_strength'],
        seed=cfg['data']['seed'],
    )
    vocab = make_vocab(dcfg)
    splits = make_dataset(dcfg, cfg['data']['n_train'], cfg['data']['n_val'],
                          cfg['data']['n_test'], vocab=vocab)
    x_train, y_train = splits['x_train'], splits['y_train']
    x_val, y_val = splits['x_val'], splits['y_val']
    x_test, y_test = splits['x_test'], splits['y_test']
    logger.info("data: train=%d val=%d test=%d V=%d L=%d", x_train.shape[0],
                x_val.shape[0], x_test.shape[0], vocab.full_size, x_train.shape[1])

    # Save data metadata
    np.savez(out_dir / "data_meta.npz",
             triggers=vocab.triggers,
             bigram=vocab.bigram,
             unigram=vocab.unigram,
             answers=vocab.answers,
             x_test=x_test.numpy(),
             y_test=y_test.numpy())

    # Build model config (used for all schemes)
    mcfg = ModelConfig(
        vocab_size=vocab.full_size,
        seq_len=cfg['data']['seq_len'] - 1,  # we predict positions 1..L-1 from 0..L-2
        d_model=cfg['model']['d_model'],
        n_heads=cfg['model']['n_heads'],
        d_head=cfg['model']['d_head'],
        n_layers=cfg['model']['n_layers'],
        use_mlp=cfg['model']['use_mlp'],
        mlp_mult=cfg['model']['mlp_mult'],
        pos_embed=cfg['model']['pos_embed'],
        tie_unembed=cfg['model']['tie_unembed'],
        pre_norm=cfg['model']['pre_norm'],
        attn_dropout=cfg['model']['attn_dropout'],
        resid_dropout=cfg['model']['resid_dropout'],
        layer_norm_eps=cfg['model']['layer_norm_eps'],
    )
    tcfg = TrainConfig(
        epochs=cfg['train']['epochs'],
        batch_size=cfg['train']['batch_size'],
        lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay'],
        grad_clip=cfg['train']['grad_clip'],
        eval_every_epoch=cfg['train']['eval_every_epoch'],
        log_every_step=cfg['train']['log_every_step'],
        n_workers=cfg['train']['n_workers'],
        use_amp=cfg['train']['use_amp'],
        label_smoothing=cfg['train']['label_smoothing'],
    )

    seeds = cfg['seeds']
    scheme_names = cfg['init_schemes']
    summary = []

    n_total = len(scheme_names) * len(seeds)
    n_done = 0
    for scheme_name in scheme_names:
        for seed in seeds:
            key = f"{scheme_name}__s{seed}"
            ckpt_path = ckpt_dir / f"{key}.pt"
            if ckpt_path.exists() and not args.force:
                logger.info("[%d/%d] EXISTS, skip: %s", n_done + 1, n_total, key)
                n_done += 1
                continue
            logger.info("[%d/%d] training %s", n_done + 1, n_total, key)

            kind, kwargs = init_scheme_to_args(scheme_name, cfg)
            # Re-seed everything for full reproducibility per (scheme, seed).
            setup_determinism(seed * 31 + 7)
            model = build_model(mcfg).to(device)
            init_model(model, kind, seed, **kwargs)

            # Save initial parameters for LMC analysis.
            init_pdict = model_to_pdict(model)
            # Init-time diagnostics — verify that prescribed roles
            # actually fire at t=0 before any training.
            x_diag_t0 = x_test[:512].to(device); y_diag_t0 = y_test[:512].to(device)
            diag_init = compute_all_diagnostics(model, x_diag_t0, y_diag_t0,
                                                 do_ablation=False)
            torch.save({
                'pdict': init_pdict, 'mcfg': asdict(mcfg),
                'diag_init': {
                    'prev_token': diag_init.prev_token.tolist(),
                    'diagonal': diag_init.diagonal.tolist(),
                    'induction': diag_init.induction.tolist(),
                    'induction_normed': diag_init.induction_normed.tolist(),
                    'copy_score': diag_init.copy_score.tolist(),
                    'pattern_entropy': diag_init.pattern_entropy.tolist(),
                    'base_loss': diag_init.base_loss,
                },
            }, ckpt_dir / f"{key}__init.pt")

            # Train
            t0 = time.time()
            history = train_model(
                model, x_train, y_train, x_val, y_val,
                tcfg, device, log_prefix=f"[{key}]"
            )
            wall = time.time() - t0

            # Test eval
            test = evaluate(model, x_test, y_test, tcfg.batch_size, device)
            # Diagnostics on test batch
            x_diag = x_test[:512].to(device); y_diag = y_test[:512].to(device)
            diag_init = None  # we recompute later from saved init
            diag_final = compute_all_diagnostics(model, x_diag, y_diag,
                                                  do_ablation=True)

            # Save final
            final_pdict = model_to_pdict(model)
            torch.save({
                'pdict': final_pdict,
                'init_pdict': init_pdict,
                'mcfg': asdict(mcfg),
                'history': history,
                'test_loss': test['loss'],
                'test_acc': test['acc'],
                'wall_s': wall,
                'scheme': scheme_name,
                'seed': seed,
                'diag_final': {
                    'prev_token': diag_final.prev_token.tolist(),
                    'diagonal': diag_final.diagonal.tolist(),
                    'induction': diag_final.induction.tolist(),
                    'induction_normed': diag_final.induction_normed.tolist(),
                    'copy_score': diag_final.copy_score.tolist(),
                    'pattern_entropy': diag_final.pattern_entropy.tolist(),
                    'ablation_loss': diag_final.ablation_loss.tolist(),
                    'base_loss': diag_final.base_loss,
                },
            }, ckpt_path)
            logger.info("[%d/%d] DONE %s: test_loss=%.4f acc=%.4f  %.1fs",
                        n_done + 1, n_total, key, test['loss'], test['acc'], wall)
            summary.append({
                'scheme': scheme_name, 'seed': seed,
                'test_loss': test['loss'], 'test_acc': test['acc'],
                'final_train_loss': history['train_loss'][-1],
                'wall_s': wall,
            })
            n_done += 1

    with open(out_dir / 'train_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    with open(out_dir / 'config_used.yaml', 'w') as f:
        yaml.safe_dump(cfg, f)
    with open(out_dir / 'env.json', 'w') as f:
        json.dump(env_snapshot(), f, indent=2, default=str)
    logger.info("Train phase complete. Summary at %s", out_dir / 'train_summary.json')


# =====================================================================
# Phase 2 — analyze
# =====================================================================

def cmd_analyze(cfg: dict, args):
    out_root = SCRIPT_DIR / cfg['out_root']
    ckpt_root = SCRIPT_DIR / cfg['ckpt_root']
    out_dir = out_root / cfg['experiment_name']
    ckpt_dir = ckpt_root / cfg['experiment_name']
    setup_logger(SCRIPT_DIR / cfg['log_root'] / cfg['experiment_name'],
                 cfg.get('log_level', 'INFO'))
    logger.info("== ANALYZE PHASE: %s ==", cfg['experiment_name'])
    setup_thread_limits(args.max_threads)
    if cfg.get('deterministic', True):
        setup_determinism(0)
    device = torch.device(cfg['device'] if torch.cuda.is_available() else 'cpu')

    seeds = cfg['seeds']
    scheme_names = cfg['init_schemes']

    # Reload data.
    data_meta = np.load(out_dir / "data_meta.npz", allow_pickle=False)
    x_test = torch.tensor(data_meta['x_test'], dtype=torch.long)
    y_test = torch.tensor(data_meta['y_test'], dtype=torch.long)

    # Load all checkpoints.
    loaded = {}
    init_loaded = {}
    init_diag_loaded = {}
    for scheme_name in scheme_names:
        for seed in seeds:
            key = f"{scheme_name}__s{seed}"
            ck = torch.load(ckpt_dir / f"{key}.pt", map_location='cpu', weights_only=False)
            ck_init = torch.load(ckpt_dir / f"{key}__init.pt", map_location='cpu', weights_only=False)
            loaded[(scheme_name, seed)] = ck
            init_loaded[(scheme_name, seed)] = ck_init['pdict']
            init_diag_loaded[(scheme_name, seed)] = ck_init.get('diag_init', None)

    # Build a single model for evaluation (same config).
    mcfg_dict = next(iter(loaded.values()))['mcfg']
    mcfg = ModelConfig(**mcfg_dict)
    model_eval = build_model(mcfg).to(device)

    n_alphas = cfg['lmc']['n_alphas']
    eval_bs = cfg['lmc']['eval_batch_size']

    # ============================================================
    # 1) Per-scheme summary: test loss/acc per seed, diagnostic means.
    # ============================================================
    per_scheme = []
    for scheme_name in scheme_names:
        seed_recs = []
        for seed in seeds:
            ck = loaded[(scheme_name, seed)]
            seed_recs.append({
                'seed': seed,
                'test_loss': ck['test_loss'],
                'test_acc': ck['test_acc'],
                'final_train_loss': ck['history']['train_loss'][-1],
                'diag_final': ck['diag_final'],
                'diag_init': init_diag_loaded[(scheme_name, seed)],
            })
        per_scheme.append({
            'scheme': scheme_name,
            'seeds': seed_recs,
            'test_loss_mean': float(np.mean([r['test_loss'] for r in seed_recs])),
            'test_loss_std':  float(np.std([r['test_loss'] for r in seed_recs])),
            'test_acc_mean':  float(np.mean([r['test_acc'] for r in seed_recs])),
            'test_acc_std':   float(np.std([r['test_acc'] for r in seed_recs])),
        })
    with open(out_dir / "per_scheme_summary.json", 'w') as f:
        json.dump(per_scheme, f, indent=2)

    # ============================================================
    # 2) Pairwise LMC analysis: within-scheme pairs.
    # ============================================================
    pair_records = []
    for scheme_name in scheme_names:
        for s_a, s_b in combinations(seeds, 2):
            ck_a = loaded[(scheme_name, s_a)]
            ck_b = loaded[(scheme_name, s_b)]
            pa = ck_a['pdict']
            pb = ck_b['pdict']
            pa_init = init_loaded[(scheme_name, s_a)]
            pb_init = init_loaded[(scheme_name, s_b)]

            # Init-time distance
            d0 = pdict_diff_l2(pa_init, pb_init)
            # Trained naive distance
            d_nv = pdict_diff_l2(pa, pb)

            # Naive barrier on test set
            t0 = time.time()
            naive_b, naive_curve, alphas = barrier_curve(
                model_eval, pa, pb, x_test, y_test, device,
                n_alphas=n_alphas, batch_size=eval_bs)

            # Find head permutation matching B to A (per-layer LSAP)
            perms = find_head_perms(pa, pb, n_layers=mcfg.n_layers)
            id_match = identity_match_rate(perms)
            pb_aligned = apply_head_perm(pb, perms)
            d_al = pdict_diff_l2(pa, pb_aligned)

            # Aligned barrier
            aligned_b, aligned_curve, _ = barrier_curve(
                model_eval, pa, pb_aligned, x_test, y_test, device,
                n_alphas=n_alphas, batch_size=eval_bs)

            # Init-time head matching (does theory pre-align at t=0?)
            perms_init = find_head_perms(pa_init, pb_init, n_layers=mcfg.n_layers)
            id_match_init = identity_match_rate(perms_init)

            wall = time.time() - t0
            rec = {
                'scheme': scheme_name,
                'seed_a': s_a, 'seed_b': s_b,
                'd0': d0,
                'd_nv': d_nv,
                'd_al': d_al,
                'naive_barrier': naive_b,
                'aligned_barrier': aligned_b,
                'naive_curve': naive_curve,
                'aligned_curve': aligned_curve,
                'alphas': alphas,
                'id_match_init': id_match_init,
                'id_match_trained': id_match,
                'perms_trained': [p.tolist() for p in perms],
                'perms_init': [p.tolist() for p in perms_init],
                'wall_s': wall,
            }
            logger.info(
                "PAIR %s s%d-s%d  d0=%.3f d_nv=%.3f d_al=%.3f  B_nv=%.4f B_al=%.4f  id_match_t=%.2f init=%.2f  %.1fs",
                scheme_name, s_a, s_b, d0, d_nv, d_al,
                naive_b, aligned_b, id_match, id_match_init, wall,
            )
            pair_records.append(rec)
    with open(out_dir / "pair_records.json", 'w') as f:
        json.dump(pair_records, f, indent=2, default=str)

    # ============================================================
    # 2b) Role-consistency analysis.
    # For each (layer, head) and each diagnostic, compute mean and std
    # across seeds of the per-head value at FINAL time. Heads with low
    # std and high (for the "expected" head) or low (for others) means
    # are doing their prescribed role consistently across seeds.
    # ============================================================
    role_consistency = {}
    for scheme_name in scheme_names:
        sentry = next(s for s in per_scheme if s['scheme'] == scheme_name)
        seed_recs = sentry['seeds']
        rc = {}
        for diag_key in ('prev_token', 'diagonal', 'induction', 'induction_normed',
                         'copy_score', 'pattern_entropy'):
            arrs_init = np.array([sd['diag_init'][diag_key] for sd in seed_recs
                                  if sd['diag_init'] is not None])
            arrs_final = np.array([sd['diag_final'][diag_key] for sd in seed_recs])
            rc[diag_key] = {
                'init_mean': arrs_init.mean(axis=0).tolist() if arrs_init.size else None,
                'init_std': arrs_init.std(axis=0).tolist() if arrs_init.size else None,
                'final_mean': arrs_final.mean(axis=0).tolist(),
                'final_std': arrs_final.std(axis=0).tolist(),
                # arg-max head per layer (for comparing "where is the role held")
                'final_argmax_per_layer_per_seed': arrs_final.argmax(axis=2).tolist(),
            }
        role_consistency[scheme_name] = rc
    with open(out_dir / "role_consistency.json", 'w') as f:
        json.dump(role_consistency, f, indent=2)

    # ============================================================
    # 3) Aggregate stats per scheme (medians like the MLP paper).
    # ============================================================
    agg = {}
    for scheme_name in scheme_names:
        recs = [r for r in pair_records if r['scheme'] == scheme_name]
        if not recs:
            continue
        agg[scheme_name] = {
            'n_pairs': len(recs),
            'd0_med': float(np.median([r['d0'] for r in recs])),
            'd0_mean': float(np.mean([r['d0'] for r in recs])),
            'd_nv_med': float(np.median([r['d_nv'] for r in recs])),
            'd_al_med': float(np.median([r['d_al'] for r in recs])),
            'naive_barrier_med': float(np.median([r['naive_barrier'] for r in recs])),
            'aligned_barrier_med': float(np.median([r['aligned_barrier'] for r in recs])),
            'naive_barrier_mean': float(np.mean([r['naive_barrier'] for r in recs])),
            'aligned_barrier_mean': float(np.mean([r['aligned_barrier'] for r in recs])),
            'id_match_trained_mean': float(np.mean([r['id_match_trained'] for r in recs])),
            'id_match_init_mean': float(np.mean([r['id_match_init'] for r in recs])),
        }
    with open(out_dir / "aggregate_summary.json", 'w') as f:
        json.dump(agg, f, indent=2)
    logger.info("Analyze phase complete. Aggregate at %s", out_dir / 'aggregate_summary.json')


# =====================================================================
# Phase 3 — figures
# =====================================================================

def cmd_figures(cfg: dict, args):
    out_root = SCRIPT_DIR / cfg['out_root']
    out_dir = out_root / cfg['experiment_name']
    fig_dir = SCRIPT_DIR / "figures" / cfg['experiment_name']
    fig_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(SCRIPT_DIR / cfg['log_root'] / cfg['experiment_name'],
                 cfg.get('log_level', 'INFO'))
    logger.info("== FIGURES PHASE: %s ==", cfg['experiment_name'])

    from src.make_figures import make_all_figures
    make_all_figures(out_dir, fig_dir, cfg)
    logger.info("Figures saved to %s", fig_dir)


# =====================================================================
# CLI
# =====================================================================

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('train', 'analyze', 'figures', 'all'):
        sp = sub.add_parser(name)
        sp.add_argument('--config', required=True, type=Path)
        sp.add_argument('--force', action='store_true',
                        help='overwrite existing checkpoints')
        sp.add_argument('--max_threads', type=int, default=8,
                        help='max CPU threads for OMP/MKL/torch')
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.cmd == 'train':
        cmd_train(cfg, args)
    elif args.cmd == 'analyze':
        cmd_analyze(cfg, args)
    elif args.cmd == 'figures':
        cmd_figures(cfg, args)
    elif args.cmd == 'all':
        cmd_train(cfg, args)
        cmd_analyze(cfg, args)
        cmd_figures(cfg, args)


if __name__ == '__main__':
    main()
