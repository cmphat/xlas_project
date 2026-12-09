"""User-started SVM training with reproducible inputs, hard-negative mining, and independent scene evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw
from scripts.train_classical import load_metadata, read_crops
from src.models.classical import (
    ClassicalTrafficSignClassifier,
    detect_candidates,
    predict_sign_gate,
    recognize_scene,
    train,
    train_sign_gate,
)
from src.evaluation.detection_metrics import (
    box_iou,
    compute_detection_map,
    evaluate_proposals_by_size,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_per_class_report,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def preflight():
    dataset = ROOT / 'data/archive/archive'
    config = ROOT / 'configs/config.yaml'
    cfg, names, codes = load_metadata(dataset, config)
    catalog = (dataset / 'classes.txt').read_text(encoding='utf-8').splitlines()
    if [c.strip() for c in catalog if c.strip()] != codes or len(names) != len(codes):
        raise ValueError('Class catalog does not match configs/config.yaml')
    split_dir = ROOT / 'outputs/metrics/split_70_15_15'
    splits = {s: (split_dir / f'{s}_files.txt').read_text(encoding='utf-8').split() for s in ('train', 'val', 'test')}
    seen_names, seen_hashes = {}, {}
    inputs = []
    for split, files in splits.items():
        if not files or len(files) != len(set(files)):
            raise ValueError(f'Empty or duplicate filenames in {split}')
        for filename in files:
            if filename in seen_names:
                raise ValueError(f'Split overlap: {filename}')
            seen_names[filename] = split
            img = dataset / 'images' / filename
            lab = dataset / 'labels' / f'{Path(filename).stem}.txt'
            ih = digest(img)
            if ih in seen_hashes and seen_hashes[ih] != split:
                raise ValueError(f'Identical image content crosses splits: {filename}')
            seen_hashes[ih] = split
            for row in lab.read_text(encoding='utf-8').splitlines():
                values = list(map(float, row.split()))
                if len(values) != 5 or not np.isfinite(values).all():
                    raise ValueError(f'Invalid label: {lab}')
                cid, x, y, w, h = values
                if cid != int(cid) or not 0 <= cid < len(names) or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f'Invalid box or class: {lab}')
            inputs.append({'split': split, 'file': filename, 'image_sha256': ih, 'label_sha256': digest(lab)})
    return dataset, cfg, names, codes, splits, inputs


def iou(a, b):
    return box_iou(a, b)


def match_scene(detections, truth, threshold=0.5):
    """Class-aware, score-ordered, one-to-one matching at fixed IoU."""
    used, tp = set(), 0
    for det in sorted(detections, key=lambda d: d['confidence'], reverse=True):
        eligible = [(iou(det['bbox'], g['bbox']), j) for j, g in enumerate(truth)
                    if j not in used and g['class_id'] == det['class_id']]
        overlap, idx = max(eligible, default=(0, -1))
        if overlap >= threshold:
            used.add(idx)
            tp += 1
    return tp, len(detections) - tp, len(truth) - tp


def _load_truth(dataset: Path, filename: str, width: int, height: int) -> list[dict]:
    truth = []
    for line in (dataset / 'labels' / f'{Path(filename).stem}.txt').read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cid, x, y, bw, bh = map(float, parts)
        truth.append({
            'class_id': int(cid),
            'bbox': [
                max(0.0, (x - bw / 2.0) * width),
                max(0.0, (y - bh / 2.0) * height),
                min(float(width), (x + bw / 2.0) * width),
                min(float(height), (y + bh / 2.0) * height),
            ],
        })
    return truth


def _mine_train_negatives(
    dataset: Path,
    train_files: list[str],
    classifier: ClassicalTrafficSignClassifier,
    pos_features: np.ndarray,
    multi_scale: bool,
    event_cb,
    max_init_neg: int = 3500,
    max_hard_neg: int = 2000,
) -> tuple[Any, dict]:
    """Mine background & hard-negative crops strictly from train split."""
    neg_crops: list[np.ndarray] = []
    extra_crops: list[np.ndarray] = []
    for idx, filename in enumerate(train_files):
        rgb = np.asarray(Image.open(dataset / 'images' / filename).convert('RGB'))
        h, w = rgb.shape[:2]
        truth = _load_truth(dataset, filename, w, h)
        cands = detect_candidates(rgb, max_candidates=16, multi_scale=multi_scale)
        for cand in cands:
            box = cand['bbox']
            max_ov = max((box_iou(box, g['bbox']) for g in truth), default=0.0)
            if max_ov >= 0.08:
                continue
            x1, y1, x2, y2 = box
            crop = rgb[y1:y2, x1:x2]
            if crop.size == 0 or min(crop.shape[:2]) < 8:
                continue
            if len(neg_crops) < max_init_neg:
                neg_crops.append(crop)
            elif len(extra_crops) < max_hard_neg * 2:
                extra_crops.append(crop)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(train_files):
            event_cb('mine_train_negatives', completed=idx + 1, total=len(train_files), negatives=len(neg_crops))
        if len(neg_crops) >= max_init_neg and len(extra_crops) >= max_hard_neg * 2:
            break

    if not neg_crops:
        return None, {'init_negatives': 0, 'hard_negatives': 0}

    neg_feat_parts = []
    for start in range(0, len(neg_crops), 64):
        neg_feat_parts.append(classifier.extract_features(neg_crops[start:start + 64]))
    neg_init_features = np.vstack(neg_feat_parts)

    event_cb('fit_sign_gate_round1', positives=len(pos_features), negatives=len(neg_init_features))
    gate_r1 = train_sign_gate(pos_features, neg_init_features, classifier.config)

    hard_features_list = []
    hard_count = 0
    if extra_crops:
        for start in range(0, len(extra_crops), 64):
            batch_feats = classifier.extract_features(extra_crops[start:start + 64])
            scores = predict_sign_gate(gate_r1, batch_feats)
            hard_idx = np.where(scores >= 0.45)[0]
            if len(hard_idx) > 0:
                hard_features_list.append(batch_feats[hard_idx])
                hard_count += len(hard_idx)
                if hard_count >= max_hard_neg:
                    break

    if hard_features_list:
        all_neg_features = np.vstack([neg_init_features, *hard_features_list])
        event_cb('fit_sign_gate_round2', positives=len(pos_features), total_negatives=len(all_neg_features), hard_negatives=hard_count)
        final_gate = train_sign_gate(pos_features, all_neg_features, classifier.config)
    else:
        final_gate = gate_r1

    return final_gate, {'init_negatives': len(neg_init_features), 'hard_negatives': hard_count}


def _select_gate_threshold_on_val(
    dataset: Path,
    val_files: list[str],
    classifier: ClassicalTrafficSignClassifier,
    multi_scale: bool,
    event_cb,
) -> tuple[float, dict]:
    """Evaluate validation scenes once and select Sign/Bg gate threshold maximizing Val F1."""
    cached_val = []
    val_proposals = []
    val_truth = []
    for idx, filename in enumerate(val_files):
        rgb = np.asarray(Image.open(dataset / 'images' / filename).convert('RGB'))
        h, w = rgb.shape[:2]
        truth = _load_truth(dataset, filename, w, h)
        val_truth.append(truth)
        cands = detect_candidates(rgb, max_candidates=20, multi_scale=multi_scale)
        val_proposals.append(cands)
        crops = []
        valid_cands = []
        for cand in cands:
            x1, y1, x2, y2 = cand['bbox']
            crop = rgb[y1:y2, x1:x2]
            if crop.size > 0 and min(crop.shape[:2]) >= 8:
                crops.append(crop)
                valid_cands.append(cand)
        if crops:
            feats = classifier.extract_features(crops)
            g_scores = predict_sign_gate(classifier.sign_gate, feats)
            pred = classifier.predict(crops, top_k=1)
            cached_val.append((truth, valid_cands, g_scores, pred))
        else:
            cached_val.append((truth, [], np.empty(0), None))
        if (idx + 1) % 50 == 0 or (idx + 1) == len(val_files):
            event_cb('tune_gate_on_val', completed=idx + 1, total=len(val_files))

    val_prop_recall = evaluate_proposals_by_size(val_proposals, val_truth, iou_threshold=0.5)

    best_thresh = 0.50
    best_f1 = -1.0
    best_prec = -1.0
    sweep = []
    for thresh in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        tp = fp = fn = 0
        for truth, valid_cands, g_scores, pred in cached_val:
            dets = []
            if pred is not None:
                for i, cand in enumerate(valid_cands):
                    gs = float(g_scores[i])
                    if gs < thresh:
                        continue
                    cid = int(pred['labels'][i])
                    svm_conf = float(pred['confidence'][i])
                    comb = float(0.55 * svm_conf + 0.25 * gs + 0.20 * float(cand['score']))
                    if comb >= 0.42:
                        dets.append({'class_id': cid, 'bbox': cand['bbox'], 'confidence': comb})
            a, b, c = match_scene(dets, truth)
            tp += a; fp += b; fn += c
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        sweep.append({'threshold': thresh, 'tp': tp, 'fp': fp, 'fn': fn, 'precision': round(prec, 4), 'recall': round(rec, 4), 'f1': round(f1, 4)})
        if (f1 > best_f1) or (abs(f1 - best_f1) < 1e-6 and prec > best_prec):
            best_f1 = f1
            best_prec = prec
            best_thresh = thresh

    return best_thresh, {'val_proposal_recall': val_prop_recall, 'threshold_sweep': sweep, 'selected_threshold': best_thresh}


def run(out, multi_scale: bool = False, use_sign_gate: bool = False, use_dodg_clbp: bool = False):
    started = time.time()
    def event(stage, **details):
        state = {'stage': stage, 'pid': os.getpid(), 'updated_at': datetime.now(timezone.utc).isoformat(),
                 'elapsed_seconds': round(time.time()-started, 1), **details}
        write_json(out / 'status.json', state)
        print(json.dumps(state, ensure_ascii=False), flush=True)

    event('preflight')
    dataset, cfg, names, codes, splits, inputs = preflight()
    cfg = json.loads(json.dumps(cfg))
    cfg.setdefault('training', {}).setdefault('classical', {})
    cfg['training']['classical']['use_dodg_clbp'] = bool(use_dodg_clbp)
    cfg.setdefault('experiment_flags', {})
    cfg['experiment_flags'] = {
        'multi_scale_proposal': bool(multi_scale),
        'sign_background_gate': bool(use_sign_gate),
        'dodg_clbp_features': bool(use_dodg_clbp),
    }

    write_json(out / 'inputs.json', inputs)
    write_json(out / 'config.json', cfg)
    write_json(out / 'splits.json', splits)
    source_files = [
        'scripts/train_observed.py',
        'scripts/train_classical.py',
        'src/models/classical.py',
        'src/preprocessing/pipeline.py',
        'src/preprocessing/dodg_clbp.py',
        'src/evaluation/metrics.py',
        'src/evaluation/detection_metrics.py',
    ]
    import sklearn
    provenance = {
        'started_at': datetime.now(timezone.utc).isoformat(),
        'pid': os.getpid(),
        'python': sys.version,
        'sklearn': sklearn.__version__,
        'numpy': np.__version__,
        'config_sha256': digest(ROOT / 'configs/config.yaml'),
        'source_sha256': {p: digest(ROOT / p) for p in source_files if (ROOT / p).exists()},
        'inputs_sha256': digest(out / 'inputs.json'),
        'dataset': str(dataset),
        'split_counts': {k: len(v) for k, v in splits.items()},
        'experiment_flags': cfg['experiment_flags'],
        'scene_score_threshold': 0.42,
        'scene_iou_threshold': 0.5,
        'limitations': 'Exact-byte overlap checked; near-duplicate/video-sequence leakage requires manual review. Negative mining uses train split only; missing GT annotations in train scenes remain a known limitation.',
    }
    write_json(out / 'provenance.json', provenance)

    classifier = ClassicalTrafficSignClassifier(cfg, names, codes)
    classifier.use_multi_scale_proposal = bool(multi_scale)

    event('read_train_crops', images=len(splits['train']))
    crops, labels, _ = read_crops(dataset, splits['train'])
    if len(set(labels)) < 2:
        raise ValueError('Training requires at least two classes')

    features = []
    for start in range(0, len(crops), 64):
        features.append(classifier.extract_features(crops[start:start+64]))
        event('extract_train_features', completed=min(start+64, len(crops)), total=len(crops))
    pos_features = np.vstack(features)
    del features, crops

    event('fit_pca_svm', crops=len(pos_features), classes=len(set(labels)), message='No epoch/percentage available for SVM fit')
    classifier.model = train(pos_features, labels, cfg)

    gate_info = {'enabled': False}
    val_tuning_info = None
    if use_sign_gate:
        gate_model, mining_stats = _mine_train_negatives(
            dataset, splits['train'], classifier, pos_features, multi_scale=multi_scale, event_cb=event
        )
        classifier.sign_gate = gate_model
        if gate_model is not None:
            best_t, val_tuning_info = _select_gate_threshold_on_val(
                dataset, splits['val'], classifier, multi_scale=multi_scale, event_cb=event
            )
            classifier.gate_threshold = float(best_t)
            gate_info = {'enabled': True, **mining_stats, 'selected_threshold_on_val': float(best_t)}

    del pos_features
    checkpoint = out / 'classical_svm.pkl'
    with checkpoint.open('wb') as f:
        pickle.dump(classifier, f)
    provenance['checkpoint_sha256'] = digest(checkpoint)
    provenance['gate_info'] = gate_info
    write_json(out / 'provenance.json', provenance)
    event('checkpoint_saved', checkpoint=str(checkpoint), sha256=provenance['checkpoint_sha256'])

    summary = {
        'checkpoint_sha256': provenance['checkpoint_sha256'],
        'experiment_flags': cfg['experiment_flags'],
        'gate_info': gate_info,
        'scope': 'GT crop classification and separate full-scene detection',
    }
    if val_tuning_info is not None:
        summary['val_gate_tuning'] = val_tuning_info

    for split in ('val', 'test'):
        event(f'read_{split}_crops')
        crops, labels, meta = read_crops(dataset, splits[split])
        predicted = []
        for start in range(0, len(crops), 64):
            predicted.extend(map(int, classifier.predict(crops[start:start+64])['labels']))
            event(f'evaluate_{split}_crops', completed=len(predicted), total=len(crops))
        summary[f'{split}_crop_metrics'] = compute_classification_metrics(labels, predicted)
        summary[f'{split}_crop_metrics']['num_samples'] = len(labels)
        rows = [{**m, 'true_class': int(t), 'predicted_class': int(p)} for m, t, p in zip(meta, labels, predicted)]
        write_json(out / f'{split}_crop_predictions.json', rows)
        compute_per_class_report(labels, predicted, names, codes).to_csv(out / f'{split}_per_class.csv', index=False)
        np.savetxt(out / f'{split}_confusion_matrix.csv', compute_confusion_matrix(labels, predicted, list(range(len(names)))), delimiter=',', fmt='%d')
        del crops

    tp = fp = fn = 0
    examples = out / 'scene_examples'
    examples.mkdir()
    test_proposals_all = []
    test_truth_all = []
    test_preds_all = []
    latencies_ms = []

    with (out / 'test_scene_predictions.jsonl').open('w', encoding='utf-8') as record:
        for idx, filename in enumerate(splits['test']):
            rgb = np.asarray(Image.open(dataset / 'images' / filename).convert('RGB'))
            h, w = rgb.shape[:2]
            truth = _load_truth(dataset, filename, w, h)
            test_truth_all.append(truth)

            cands = detect_candidates(rgb, max_candidates=20, multi_scale=multi_scale)
            test_proposals_all.append(cands)

            scene_res = recognize_scene(rgb, classifier, min_confidence=0.42, max_candidates=20)
            detections = scene_res['detections']
            latencies_ms.append(float(scene_res['inference_ms']))
            test_preds_all.append(detections)

            a, b, c = match_scene(detections, truth)
            tp += a; fp += b; fn += c
            record.write(json.dumps({'file': filename, 'truth': truth, 'predictions': detections, 'tp': a, 'fp': b, 'fn': c}, ensure_ascii=False) + '\n')
            record.flush()
            if idx < 20:
                canvas = Image.fromarray(rgb)
                draw = ImageDraw.Draw(canvas)
                for boxes, color, prefix in ((truth, 'lime', 'GT'), (detections, 'red', 'PRED')):
                    for box in boxes:
                        draw.rectangle(box['bbox'], outline=color, width=2)
                        draw.text(tuple(box['bbox'][:2]), f"{prefix} {codes[box['class_id']]}", fill=color)
                canvas.save(examples / f'{idx:03d}.jpg')
            event('evaluate_test_scenes', completed=idx+1, total=len(splits['test']), tp=tp, fp=fp, fn=fn)

    test_prop_recall = evaluate_proposals_by_size(test_proposals_all, test_truth_all, iou_threshold=0.5)
    test_map_res = compute_detection_map(test_preds_all, test_truth_all, iou_threshold=0.5)
    summary['test_proposal_recall'] = test_prop_recall
    summary['test_scene_map'] = test_map_res
    summary['test_scene_metrics'] = {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': tp / max(1, tp + fp),
        'recall': tp / max(1, tp + fn),
        'f1': 2 * tp / max(1, 2 * tp + fp + fn),
        'false_positives_per_image': round(fp / max(1, len(splits['test'])), 3),
        'avg_scene_latency_ms': round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        'map50_voc': test_map_res['map'],
        'iou': 0.5,
        'score_threshold': 0.42,
        'images': len(splits['test']),
        'note': 'Fixed-threshold class-aware matching + VOC all-point AP@0.5; no test-set tuning.',
    }
    write_json(out / 'summary.json', summary)
    event('completed', checkpoint=str(checkpoint))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--multi-scale', action='store_true', help='Step C: multi-resolution upper-band proposal')
    parser.add_argument('--use-sign-gate', action='store_true', help='Step D: binary Sign/Bg gate + train hard-negative mining')
    parser.add_argument('--use-dodg-clbp', action='store_true', help='Step E: append 2D DoDG+CLBP texture features')
    args = parser.parse_args()
    if args.check_only:
        _, _, names, _, splits, _ = preflight()
        print(json.dumps({'classes': len(names), 'splits': {k: len(v) for k,v in splits.items()}, 'training_started': False}))
        return
    if args.run_dir is None:
        parser.error('--run-dir is required for training')
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'status.json').exists():
        raise ValueError('Run directory already used; choose a new directory')
    try:
        run(
            out,
            multi_scale=args.multi_scale,
            use_sign_gate=args.use_sign_gate,
            use_dodg_clbp=args.use_dodg_clbp,
        )
    except BaseException as exc:
        write_json(out / 'status.json', {'stage': 'failed', 'error': str(exc), 'pid': os.getpid()})
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
