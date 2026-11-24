import argparse
import hashlib
import json
import logging
from pathlib import Path
import random
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vmamba_imports import CHECKPOINT_DIR, DATASET, RESULTS, VMAMBA_COMMIT, VMAMBA_ROOT, build_model, csms6s
from config import _C
from data.build import build_dataset, build_transform
from ptq.convert import prepare, set_mode, quantize_weights, coverage, replace_gelu
from ptq.gelu_lut import GELULUT
from ptq.observer import MinMaxObserver


CONFIG = 'classification/configs/vssm/vmambav2v_tiny_224.yaml'
CHECKPOINT = 'vssm1_tiny_0230s_ckpt_epoch_264.pth'
CHECKPOINT_URL = 'https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/' + CHECKPOINT
CHECKPOINT_SHA256 = 'd855b57224a652bc692804932f88dc3a39b9028e64be99f745a7fd6792ca672a'


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def sample_manifest(dataset):
    h = hashlib.sha256()
    for filename, label in dataset.samples:
        p = Path(filename)
        s = p.stat()
        item = [str(p.relative_to(DATASET)), label, s.st_dev, s.st_ino, s.st_size,
                s.st_mtime_ns, s.st_ctime_ns]
        h.update(json.dumps(item, separators=(',', ':')).encode() + b'\n')
    return h.hexdigest()


@torch.inference_mode()
def calibrate_gelu(model, loader, knots):
    modules = {name: m for name, m in model.named_modules() if isinstance(m, torch.nn.GELU)}
    assert modules and all(m.approximate == 'none' for m in modules.values())
    observers = {name: MinMaxObserver() for name in modules}
    handles = []
    for name, module in modules.items():
        observer = observers[name]
        observer.mode = 'observe'

        def observe(module, inputs, observer=observer):
            observer(inputs[0])

        handles.append(module.register_forward_pre_hook(observe))
    for images, _ in loader:
        with torch.autocast('cuda', dtype=torch.float16):
            model(images.cuda(non_blocking=True))
    for handle in handles:
        handle.remove()

    ranges = {}
    errors = {}
    handles = []
    for name, module in modules.items():
        observer = observers[name]
        assert observer.observe_calls == len(loader), name
        lo, hi = float(observer.minimum), float(observer.maximum)
        ranges[name] = dict(min=lo, max=hi, input_dtype=observer.input_dtype,
                            observe_calls=observer.observe_calls)
        lut = GELULUT(lo, hi, knots).cuda()
        errors[name] = dict(elements=0, totals=torch.zeros(3, device='cuda', dtype=torch.float64))

        def compare(module, inputs, output, lut=lut, error=errors[name]):
            x = inputs[0]
            approx = lut(x)
            delta = (approx.float() - output.float()).abs()
            totals = error['totals']
            totals[0] += delta.sum(dtype=torch.float64)
            totals[1] += delta.square().sum(dtype=torch.float64)
            totals[2] = torch.maximum(totals[2], delta.max())
            error['elements'] += delta.numel()

        handles.append(module.register_forward_hook(compare))
    for images, _ in loader:
        with torch.autocast('cuda', dtype=torch.float16):
            model(images.cuda(non_blocking=True))
    for handle in handles:
        handle.remove()

    total_abs = total_sq = max_abs = elements = 0
    for name, error in errors.items():
        abs_sum, sq_sum, peak = error['totals'].tolist()
        n = error['elements']
        ranges[name].update(elements=n, mae=abs_sum/n, mse=sq_sum/n, max_abs_error=peak)
        total_abs += abs_sum
        total_sq += sq_sum
        max_abs = max(max_abs, peak)
        elements += n
    return ranges, dict(elements=elements, mae=total_abs/elements,
                        mse=total_sq/elements, max_abs_error=max_abs)


def evaluate(model, val_loader, sample_images, mode, log):
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        smoke = model(sample_images)
    assert bool(torch.isfinite(smoke).all()) and smoke.shape == (len(sample_images), 1000)
    log.info('SMOKE %s passed', mode)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    seen = correct1 = correct5 = 0
    prediction_hash = hashlib.sha256()
    with torch.inference_mode():
        for index, (images, labels) in enumerate(val_loader):
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16):
                logits = model(images)
            assert logits.shape == (len(labels), 1000) and bool(torch.isfinite(logits).all()), (mode, index)
            predicted = logits.topk(5, dim=1, largest=True, sorted=True).indices
            matches = predicted.eq(labels[:, None])
            correct1 += int(matches[:, 0].sum())
            correct5 += int(matches.any(dim=1).sum())
            seen += len(labels)
            prediction_hash.update(predicted.cpu().numpy().tobytes())
            if index%25 == 0 or index+1 == len(val_loader):
                log.info('%s batch=%d/%d images=%d/50000 top1=%.4f top5=%.4f elapsed_s=%.2f',
                         mode, index+1, len(val_loader), seen, 100*correct1/seen, 100*correct5/seen, time.perf_counter()-start)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    assert seen == 50000
    return dict(status='completed', num_images=seen, correct_top1=correct1, correct_top5=correct5,
                top1=100*correct1/seen, top5=100*correct5/seen, elapsed_seconds=elapsed,
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),
                prediction_indices_sha256=prediction_hash.hexdigest(),
                finished_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat())


def log_accuracy(log, model_name, mode, metrics):
    log.info('Model=%s | Quantization=%s | Evaluated Images=%d | Top-1=%.3f%% | Top-5=%.3f%%',
             model_name, mode, metrics['num_images'], metrics['top1'], metrics['top5'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['tiny', 'small', 'base'], default='tiny')
    parser.add_argument('--config', type=Path, help='YAML path relative to VMAMBA_ROOT, or an absolute path')
    parser.add_argument('--checkpoint', type=Path, help='Official checkpoint path relative to VMAMBA_CHECKPOINT_DIR, or an absolute path')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--quantize-head', action=argparse.BooleanOptionalAction, default=True)
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument('--fp16-only', action='store_true', help='Run a fresh FP16 validation without calibration')
    evaluation.add_argument('--gelu-lut', action='store_true')
    parser.add_argument('--gelu-knots', type=int, default=1024)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Check the NVIDIA driver before running ImageNet evaluation.')

    out = RESULTS / 'ptq'
    out.mkdir(parents=True, exist_ok=True)
    expanded = args.model != 'tiny'
    model_name, config_path, checkpoint_path, checkpoint_url = 'VMamba-T[s1l8]', CONFIG, CHECKPOINT, CHECKPOINT_URL
    reference = 82.6
    if expanded:
        suffix, epoch, reference = ('S', 222, 83.6) if args.model == 'small' else ('B', 237, 83.9)
        filename = f'vssm_{args.model}_0229_ckpt_epoch_{epoch}.pth'
        model_name = f'VMamba-{suffix}[s2l15]'
        config_path = f'classification/configs/vssm/vmambav2_{args.model}_224.yaml'
        checkpoint_path = filename
        checkpoint_url = f'https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/{filename}'
    config_path = str(args.config) if args.config is not None else config_path
    checkpoint_path = str(args.checkpoint) if args.checkpoint is not None else checkpoint_path
    if args.fp16_only:
        modes = []
    elif expanded:
        modes = [mode for mode in ['w8a8', 'w8a8_gelu_lut'] if not (out/f'{args.model}_{mode}.json').exists()]
        if not modes:
            raise FileExistsError(f'{model_name} PTQ results are already saved')
    elif args.gelu_lut:
        modes = [mode for mode in ['gelu_lut', 'w8a8_gelu_lut']
                 if not (out/f'tiny_{mode}.json').exists()]
        if not modes:
            raise FileExistsError('Both GELU LUT evaluations are already saved')
    else:
        modes = ['w8a32', 'w8a8']
        if any((out/f'tiny_{mode}.json').exists() for mode in modes):
            raise FileExistsError('Use a separate results directory for a new PTQ run')
    log = logging.getLogger('ptq')
    log.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    log.addHandler(console)
    file_handlers = []
    for mode in modes:
        handler = logging.FileHandler(out/f'{args.model}_{mode}.log', mode='a')
        handler.setFormatter(formatter)
        log.addHandler(handler)
        file_handlers.append(handler)
    logging.captureWarnings(True)
    assert csms6s.WITH_SELECTIVESCAN_OFLEX
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    start_time = datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
    expected_hash = {
        'tiny': CHECKPOINT_SHA256,
        'small': 'c540366e366d81acf69251810e7ea7268e0ca8bcb6843f3b773c1f0105bd30cb',
        'base': '61aec3c5a67cc351dbb8a04c0a3ff76de213e01ff387cc349f94e497ce377452',
    }[args.model]
    checkpoint_hash = file_hash(CHECKPOINT_DIR / checkpoint_path)
    if checkpoint_hash != expected_hash:
        raise ValueError(f'Unexpected SHA256 for {checkpoint_path}: {checkpoint_hash}')
    import selective_scan_cuda_oflex
    extension_hash = file_hash(selective_scan_cuda_oflex.__file__)
    config = _C.clone()
    config.merge_from_file(str(VMAMBA_ROOT / config_path))
    config.DATA.DATA_PATH = str(DATASET)
    config.freeze()
    model = build_model(config)
    if expanded:
        assert list(config.MODEL.VSSM.DEPTHS) == [2, 2, 15, 2]
        assert config.MODEL.VSSM.SSM_RATIO == 2.0
    checkpoint = torch.load(CHECKPOINT_DIR / checkpoint_path, map_location='cpu', weights_only=True)
    state = checkpoint['model']
    model_state = model.state_dict()
    checkpoint_audit = dict(strict=True, container_keys=list(checkpoint), state_dict_key='model',
                            tensors=len(state), model_tensors=len(model_state),
                            parameter_count=sum(p.numel() for p in model.parameters()),
                            raw_missing_keys=sorted(model_state.keys()-state.keys()),
                            raw_unexpected_keys=sorted(state.keys()-model_state.keys()),
                            raw_shape_mismatches={k: [list(state[k].shape), list(model_state[k].shape)]
                                                  for k in state.keys() & model_state.keys()
                                                  if state[k].shape != model_state[k].shape})
    model.load_state_dict(state, strict=True)
    del checkpoint, state, model_state
    model.cuda().eval()
    val, classes = build_dataset(False, config)
    assert len(val) == 50000 and classes == 1000
    val_manifest = sample_manifest(val)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                            pin_memory=True, drop_last=False)
    if args.fp16_only:
        sample_images = next(iter(val_loader))[0][:2].cuda()
    else:
        train = ImageFolder(str(DATASET/'train'), transform=build_transform(False, config))
        assert len(train) == 1281167 and train.class_to_idx == val.class_to_idx
    sample_file = out / 'calibration_samples.txt'
    if args.gelu_lut and not expanded:
        if not (out / 'tiny_w8a8.json').is_file():
            raise FileNotFoundError('Run Tiny PTQ once without --gelu-lut to generate its frozen calibration.')
        saved_calibration = json.loads((out / 'calibration_512.json').read_text())
        saved_metrics = json.loads((out / 'tiny_w8a8.json').read_text())
        if saved_calibration != saved_metrics['calibration']:
            raise ValueError('Tiny calibration differs from the completed W8A8 run')
        assert args.seed == saved_calibration['seed']
        assert args.batch_size == saved_metrics['batch_size']
        assert args.quantize_head == saved_metrics['quantization_config']['quantize_head']
        assert file_hash(sample_file) == saved_calibration['samples_sha256']
    if not args.fp16_only:
        generator = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(len(train), generator=generator)[:512].tolist()
        paths = [str(Path(train.samples[i][0]).relative_to(DATASET)) for i in indices]
        paths_text = '\n'.join(paths) + '\n'
        if sample_file.exists():
            assert sample_file.read_text() == paths_text, 'Calibration list differs from the selected seed'
        else:
            sample_file.write_text(paths_text)
        selected = Subset(train, indices)
        calibration_loader = DataLoader(selected, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                                        pin_memory=True, drop_last=False)
        sample_images = next(iter(calibration_loader))[0][:2].cuda()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        original_output = model(sample_images)
    assert original_output.shape == (len(sample_images), 1000) and bool(torch.isfinite(original_output).all())
    provenance = dict(model=model_name, config=config_path, checkpoint=checkpoint_path, checkpoint_url=checkpoint_url,
                      checkpoint_sha256=checkpoint_hash, checkpoint_audit=checkpoint_audit,
                      stage_depths=list(config.MODEL.VSSM.DEPTHS), stage_channels=list(model.dims),
                      upstream_git_commit=VMAMBA_COMMIT,
                      environment=dict(pytorch=torch.__version__, cuda=torch.version.cuda,
                                       gpu=torch.cuda.get_device_name(0), extension_sha256=extension_hash),
                      dataset=str(DATASET/'val'), manifest_sha256=val_manifest, preprocessing=str(val.transform), batch_size=args.batch_size,
                      workers=args.workers, world_size=1, drop_last=False, started_at=start_time)
    baseline_path = out/f'{args.model}_fp16.json'
    baseline = None
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
        for key in ['config', 'checkpoint_sha256', 'batch_size', 'dataset', 'manifest_sha256']:
            assert baseline[key] == provenance[key], key
        assert baseline['num_images'] == 50000 and baseline['status'] == 'completed'
    if baseline is None or args.fp16_only:
        handler = logging.FileHandler(out/f'{args.model}_fp16.log', mode='a')
        handler.setFormatter(formatter)
        log.addHandler(handler)
        baseline = dict(provenance, mode='fp16', precision='AMP FP16, original FP32 weights',
                        official_top1=reference, **evaluate(model, val_loader, sample_images, 'fp16', log))
        baseline['delta_official_top1_pp'] = round(baseline['top1'] - reference, 6)
        assert sample_manifest(val) == val_manifest
        write_json(baseline_path, baseline)
        log_accuracy(log, model_name, 'FP16', baseline)
        log.removeHandler(handler)
        handler.close()
    if expanded:
        assert abs(baseline['top1'] - reference) <= 0.10, (
            f'{model_name} FP16 {baseline["top1"]:.3f}% differs from official {reference:.1f}% by >0.10 pp'
        )
    if args.fp16_only:
        return
    if args.gelu_lut or expanded:
        log.info('GELU calibration and approximation audit on original AMP FP16 model, train=512')
        ranges, approximation = calibrate_gelu(model, calibration_loader, args.gelu_knots)
        gelu = dict(knots=args.gelu_knots, range_policy='per module observed input min/max',
                    calibration_model='original weights and exact GELU, AMP FP16',
                    samples_file=sample_file.name, images=512,
                    samples_sha256=file_hash(sample_file), preprocessing=str(train.transform),
                    interpolation='FP32 linear, clip to endpoints, cast to input dtype',
                    error_reference='original nn.GELU output on the same calibration input',
                    layers=ranges, approximation=approximation)
        log.info('GELU approximation %s', approximation)
    targets = prepare(model, args.quantize_head)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        prepared_output = model(sample_images)
    parity = float((original_output-prepared_output).abs().max())
    assert torch.equal(original_output, prepared_output), f'Unquantized forward differs: {parity}'
    log.info('START %s VMamba=%s', start_time, VMAMBA_COMMIT)
    log.info('FP BYPASS parity exact=True max_abs_error=%s targets=%d head=%s', parity, len(targets), args.quantize_head)
    if args.gelu_lut and not expanded:
        calibration = saved_calibration
        stats = calibration['statistics']
        assert set(stats) == set(targets)
        for name, target in targets.items():
            observer = target['observer']
            saved = stats[name]
            device = target['parameter'].device
            observer.minimum = torch.tensor(saved['min'], device=device, dtype=torch.float32)
            observer.maximum = torch.tensor(saved['max'], device=device, dtype=torch.float32)
            observer.scale = torch.tensor(saved['scale'], device=device, dtype=torch.float32)
            observer.zero_point = torch.tensor(saved['zero_point'], device=device, dtype=torch.float32)
            observer.input_shape = saved['input_shape']
            observer.input_dtype = saved['input_dtype']
            observer.observe_calls = saved['observe_calls']
            observer.frozen = True
        log.info('W8A8 reused %d frozen observer records from calibration_512.json', len(stats))
        replace_gelu(model, ranges, args.gelu_knots)
        ranges_file = out/'gelu_lut_ranges.json'
        if ranges_file.exists():
            existing = json.loads(ranges_file.read_text())
            existing['samples_file'] = Path(existing['samples_file']).name
            assert existing == gelu, 'Existing LUT calibration differs'
        else:
            write_json(ranges_file, gelu)
    else:
        selection = 'torch.randperm(sorted ImageFolder train indices)[:512]'
        log.info('CALIBRATION train=512 seed=%d selection=%s transform=%s', args.seed, selection, train.transform)
        set_mode(targets, 'observe')
        seen = 0
        with torch.inference_mode():
            for images, _ in calibration_loader:
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = model(images.cuda(non_blocking=True))
                assert bool(torch.isfinite(logits).all())
                seen += len(images)
                log.info('CALIBRATION images=%d/512', seen)
        assert seen == 512
        for target in targets.values():
            observer = target['observer']
            observer.freeze()
            assert observer.observe_calls == len(calibration_loader)
        stats = {name:t['observer'].statistics() for name, t in targets.items()}
        calibration = dict(images=512, seed=args.seed, selection=selection,
                         samples_file=sample_file.name, samples_sha256=file_hash(sample_file),
                         preprocessing=str(train.transform), observer_model='original FP32 weights, AMP FP16 forward; FP32 statistics',
                         zero_included_in_range=True, statistics=stats)
        path = out/f'{args.model}_calibration_512.json' if expanded else out/'calibration_512.json'
        if expanded and len(modes) == 1:
            completed = 'w8a8' if modes[0] == 'w8a8_gelu_lut' else 'w8a8_gelu_lut'
            prior = json.loads((out/f'{args.model}_{completed}.json').read_text())
            if (prior['calibration']['statistics'] != stats
                    or prior['calibration']['samples_sha256'] != calibration['samples_sha256']):
                raise ValueError('Calibration differs from the completed PTQ run. Use a fresh results directory.')
            if completed == 'w8a8_gelu_lut':
                prior_lut = prior['gelu_lut']
                if prior_lut['layers'] != ranges or prior_lut['knots'] != args.gelu_knots:
                    raise ValueError('GELU calibration differs from the completed LUT run.')
        write_json(path, calibration)
        if expanded:
            write_json(out/f'{args.model}_gelu_lut_ranges.json', gelu)
    excluded_names = set(dict(model.named_parameters()))-{t['parameter_name'] for t in targets.values()}
    original_excluded = {n:p.detach().clone() for n, p in model.named_parameters() if n in excluded_names}
    common = dict(provenance,
                precision='AMP FP16 with FP32 QDQ arithmetic; FP32 weights containing dequantized values',
                calibration=calibration, fp16_baseline=dict(top1=baseline['top1'], top5=baseline['top5']),
                quantization_config=dict(weight_bits=8, weight_dtype='int8', weight_range=[-127, 127], weight_zero_point=0,
                                         weight_granularity='per output channel; SS2D separately for each (group,output)',
                                         activation_bits=8, activation_dtype='uint8', activation_range=[0, 255],
                                         activation_granularity='one scalar scale/zero-point per operation input',
                                         activation_calibration='static MinMax, include zero', rounding='torch.round: ties to even',
                                         scale_floor=1e-8, quantize_head=args.quantize_head, bias_quantized=False,
                                         gelu_lut=False, integer_kernels=False, training=False),
                forward_bypass_max_abs_error=parity)
    # Calibration entries are copied into each final JSON for standalone reproducibility.
    for position, mode in enumerate(modes):
        for handler in file_handlers:
            log.removeHandler(handler)
        log.addHandler(file_handlers[position])
        if mode in ['w8a32', 'w8a8_gelu_lut'] or expanded:
            if not all(t['weight_quantized'] for t in targets.values()):
                quantize_weights(targets)
            assert all(torch.equal(dict(model.named_parameters())[n], p) for n, p in original_excluded.items())
            log.info('WEIGHTS ready; original biases/scan/norm verified')
        activation_enabled = mode in ['w8a8', 'w8a8_gelu_lut']
        lut_enabled = mode in ['gelu_lut', 'w8a8_gelu_lut']
        if expanded and lut_enabled:
            replace_gelu(model, ranges, args.gelu_knots)
            assert sum(isinstance(m, GELULUT) for m in model.modules()) == len(ranges)
        set_mode(targets, 'quantize' if activation_enabled else 'off')
        before_calls = {n:t['observer'].quantize_calls for n, t in targets.items()}
        measured = evaluate(model, val_loader, sample_images, mode, log)
        assert stats == {n:t['observer'].statistics() for n, t in targets.items()}, 'Observer updated during evaluation'
        for n, t in targets.items():
            expected = len(val_loader)+1 if activation_enabled else 0
            assert t['observer'].quantize_calls-before_calls[n] == expected, n
        assert sample_manifest(val) == val_manifest
        assert file_hash(selective_scan_cuda_oflex.__file__) == extension_hash
        metrics = dict(common, **measured, mode=mode, activation_quantization_enabled=activation_enabled,
                     coverage=coverage(model, targets),
                     fp16_drop_top1_percentage_points=baseline['top1']-measured['top1'],
                     fp16_drop_top5_percentage_points=baseline['top5']-measured['top5'],
                     observers_unchanged=True)
        if lut_enabled:
            metrics['gelu_lut'] = gelu
            metrics['quantization_config'] = dict(common['quantization_config'], gelu_lut=True,
                                                  weight_enabled=activation_enabled,
                                                  activation_enabled=activation_enabled)
            metrics['coverage']['excluded_operations'].remove('GELU')
            if mode == 'gelu_lut':
                metrics['precision'] = 'AMP FP16 with FP32 GELU LUT interpolation and original weights'
        write_json(out/f'{args.model}_{mode}.json', metrics)
        label = mode.upper().replace('_GELU_LUT', ' + GELU LUT').replace('_', ' ')
        log_accuracy(log, model_name, label, measured)


if __name__ == '__main__':
    main()
