import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vmamba_imports import CHECKPOINT_DIR, DATASET, RESULTS, VMAMBA_ROOT, build_model, csms6s
from config import _C
from data.build import build_dataset, build_transform
from ptq.convert import prepare, quantize_weights, replace_gelu, set_mode
from ptq.observer import MinMaxObserver


MODELS = {
    'tiny': ('vmambav2v_tiny_224.yaml', 'vssm1_tiny_0230s_ckpt_epoch_264.pth',
             'd855b57224a652bc692804932f88dc3a39b9028e64be99f745a7fd6792ca672a'),
    'small': ('vmambav2_small_224.yaml', 'vssm_small_0229_ckpt_epoch_222.pth',
              'c540366e366d81acf69251810e7ea7268e0ca8bcb6843f3b773c1f0105bd30cb'),
    'base': ('vmambav2_base_224.yaml', 'vssm_base_0229_ckpt_epoch_237.pth',
             '61aec3c5a67cc351dbb8a04c0a3ff76de213e01ff387cc349f94e497ce377452'),
}
MODES = ('fp16', 'w8a32', 'w8a8', 'gelu_lut', 'w8a8_gelu_lut')


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    Path(stream.name).replace(path)


def model_config(name, path=None):
    config = _C.clone()
    path = path or Path('classification/configs/vssm') / MODELS[name][0]
    config.merge_from_file(str(VMAMBA_ROOT / path))
    config.DATA.DATA_PATH = str(DATASET)
    config.freeze()
    return config


def load_checkpoint(name, checkpoint=None):
    path = CHECKPOINT_DIR / (checkpoint or MODELS[name][1])
    if file_hash(path) != MODELS[name][2]:
        raise ValueError(f'Unexpected SHA256 for {path}')
    return torch.load(path, map_location='cpu', weights_only=True)['model']


def load_model(config, state):
    assert csms6s.WITH_SELECTIVESCAN_OFLEX
    model = build_model(config)
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def model_identity(name, config):
    return dict(model=name, checkpoint_sha256=MODELS[name][2],
                model_config_sha256=hashlib.sha256(config.MODEL.dump().encode()).hexdigest())


def cached_calibration(path, source):
    if path.is_file():
        data = json.loads(path.read_text())
        if data.get('source') == source:
            return data
    return None


@torch.inference_mode()
def calibrate(model, loader, targets, gelus):
    set_mode(targets, 'observe')
    observers = {name: MinMaxObserver() for name in gelus}
    handles = []
    for name, module in gelus.items():
        def observe(module, inputs, observer=observers[name]):
            observer.update(inputs[0])
        handles.append(module.register_forward_pre_hook(observe))

    with torch.autocast('cuda', dtype=torch.float16):
        for images, _ in loader:
            model(images.cuda(non_blocking=True))
    for handle in handles:
        handle.remove()

    stats = {}
    for name, target in targets.items():
        observer = target['observer']
        observer.freeze()
        stats[name] = observer.statistics()
    ranges = {name: dict(min=float(obs.minimum), max=float(obs.maximum)) for name, obs in observers.items()}
    return stats, ranges


def prepare_calibration(model, config, val, args, out, targets, use_lut):
    train = ImageFolder(DATASET / 'train', transform=build_transform(False, config))
    assert len(train) == 1281167 and train.class_to_idx == val.class_to_idx
    indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed))[:512].tolist()
    samples = ''.join(f'{Path(train.samples[i][0]).relative_to(DATASET)}\n' for i in indices)
    prefix = '' if args.model == 'tiny' else args.model + '_'
    sample_file = out / (prefix + 'calibration_samples.txt')
    activation_file = out / (prefix + 'calibration_512.json')
    gelu_file = out / (prefix + 'gelu_lut_ranges.json')
    source = dict(**model_identity(args.model, config), images=len(indices),
                  samples_sha256=hashlib.sha256(samples.encode()).hexdigest(), seed=args.seed,
                  batch_size=args.batch_size, quantize_head=args.quantize_head, preprocessing=str(train.transform))

    activation = cached_calibration(activation_file, source) if targets else None
    if activation is not None:
        stats = activation['statistics']
        if stats.keys() != targets.keys():
            raise ValueError('Activation calibration does not match the quantized operations')
        for name, target in targets.items():
            obs, saved = target['observer'], stats[name]
            obs.minimum, obs.maximum, obs.scale, obs.zero_point = torch.tensor(
                [saved[k] for k in ('min', 'max', 'scale', 'zero_point')],
                dtype=torch.float32, device=target['parameter'].device)
            obs.input_shape, obs.input_dtype = saved['input_shape'], saved['input_dtype']
            obs.observe_calls, obs.frozen = saved['observe_calls'], True

    gelu = cached_calibration(gelu_file, source) if use_lut else None
    gelus = {}
    if use_lut and gelu is None:
        gelus = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.GELU)}
        assert gelus and all(m.approximate == 'none' for m in gelus.values())
    unfrozen = targets if activation is None else {}
    if unfrozen or gelus:
        loader = DataLoader(Subset(train, indices), batch_size=args.batch_size, num_workers=args.workers,
                            pin_memory=True)
        stats, ranges = calibrate(model, loader, unfrozen, gelus)
        if unfrozen:
            write_json(activation_file, dict(source=source, statistics=stats))
        if gelus:
            gelu = dict(source=source, layers=ranges)
    if not sample_file.exists() or sample_file.read_text() != samples:
        sample_file.write_text(samples)
    if use_lut:
        replace_gelu(model, gelu['layers'], args.gelu_knots)
        if gelu.get('knots') != args.gelu_knots:
            write_json(gelu_file, dict(gelu, knots=args.gelu_knots))


@torch.inference_mode()
def evaluate(model, loader):
    correct1 = correct5 = seen = 0
    with torch.autocast('cuda', dtype=torch.float16):
        for images, labels in loader:
            logits = model(images.cuda(non_blocking=True))
            assert logits.shape == (len(labels), 1000)
            torch._assert_async(torch.isfinite(logits).all(), 'Non-finite logits')
            matches = logits.topk(5, dim=1).indices.eq(labels.cuda(non_blocking=True)[:, None])
            correct1 += matches[:, 0].sum()
            correct5 += matches.any(dim=1).sum()
            seen += len(labels)
    assert seen == len(loader.dataset)
    return dict(num_images=seen, top1=100 * int(correct1) / seen, top5=100 * int(correct5) / seen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODELS, default='tiny')
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--config', type=Path, help='Absolute path or YAML path relative to VMAMBA_ROOT')
    parser.add_argument('--checkpoint', type=Path, help='Absolute path or filename in VMAMBA_CHECKPOINT_DIR')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--quantize-head', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--gelu-knots', type=int, default=1024)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = True
    config = model_config(args.model, args.config)
    model = load_model(config, load_checkpoint(args.model, args.checkpoint))
    val, classes = build_dataset(False, config)
    assert len(val) == 50000 and classes == 1000
    loader = DataLoader(val, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    out = RESULTS / 'ptq'
    out.mkdir(parents=True, exist_ok=True)
    use_activations = args.mode in ('w8a8', 'w8a8_gelu_lut')
    use_lut = args.mode in ('gelu_lut', 'w8a8_gelu_lut')
    targets = prepare(model, args.quantize_head) if args.mode.startswith('w8') else {}
    if use_activations or use_lut:
        prepare_calibration(model, config, val, args, out, targets if use_activations else {}, use_lut)
    if targets:
        quantize_weights(targets)
    if use_activations:
        set_mode(targets, 'quantize')
    metrics = evaluate(model, loader)
    result = dict(model=args.model, mode=args.mode, batch_size=args.batch_size, **metrics)
    if targets:
        result['quantize_head'] = args.quantize_head
    if use_activations or use_lut:
        result['seed'] = args.seed
    if use_lut:
        result['gelu_knots'] = args.gelu_knots
    write_json(out / f'{args.model}_{args.mode}.json', result)
    print(f"VMamba-{args.model.title()} {args.mode} ({metrics['num_images']} images)  "
          f"Top-1 {metrics['top1']:.3f}%  Top-5 {metrics['top5']:.3f}%")


if __name__ == '__main__':
    main()
