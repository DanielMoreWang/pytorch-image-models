"""Convert flat WebDataset JPEG/CLS shards to byte-preserving ImageFolder splits."""
import argparse
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from PIL import Image
from tqdm import tqdm

SPLITS = ('train', 'val')


def child(root: Path, name: str) -> Path:
    """Reject paths outside the configured tree, including symlink redirects."""
    part = Path(name)
    if part.is_absolute() or '..' in part.parts or not part.parts:
        raise ValueError(f'Unsafe relative path {name!r}')
    path = root
    for component in part.parts:
        path /= component
        if path.is_symlink():
            raise ValueError(f'Unexpected symlink {path}')
    return path


def atomic_write(path: Path, data: bytes, replace: bool = True) -> None:
    """Publish a complete file, without clobbering concurrent creations by default for JPEGs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix='.prepare-', delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(data)
            out.close()
            if replace:
                temp.replace(path)
            else:
                os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def save_json(root: Path, name: str, data: dict) -> None:
    atomic_write(child(root, name), (json.dumps(data, indent=2, sort_keys=True) + '\n').encode())


def check_space(paths: dict, shards: list, expected: dict, classes: int, writing: bool) -> None:
    """Estimate remaining allocation per filesystem, crediting existing regular images."""
    volumes = {}
    for split in SPLITS:
        root = paths[split]
        base = next(p for p in (root, *root.parents) if p.exists())
        volume = volumes.setdefault(base.stat().st_dev, [base, 0, 0])
        count = expected[split + '_samples']
        size = sum(p.stat().st_size for s, _, p in shards if s == split)
        if root.exists():
            for folder in root.iterdir():
                if folder.is_symlink() or not folder.is_dir():
                    raise ValueError(f'Unexpected split entry {folder}')
                for file in folder.iterdir():
                    if file.is_symlink() or not file.is_file():
                        raise ValueError(f'Unexpected class entry {file}')
                    count -= 1
                    size -= file.stat().st_size
        volume[1] += max(size, 0) + max(count, 0) * 4096
        volume[2] += max(count, 0) + classes + 4
    print('Filesystem capacity may exceed your user quota.')
    for base, size, nodes in volumes.values():
        free = shutil.disk_usage(base).free
        stat = os.statvfs(base) if hasattr(os, 'statvfs') else None
        available = stat.f_favail if stat and stat.f_files and stat.f_favail >= 0 else None
        print(f'{base}: estimated additional {size / 1e9:.3f} GB, free {free / 1e9:.3f} GB, '
              f'inodes needed ~{nodes}, available {available}')
        if writing and (free < size or (available is not None and available < nodes)):
            raise ValueError('Insufficient estimated space or inodes')


def read_label(data: bytes, classes: int) -> int:
    """Accept only unambiguous ASCII decimal class indices."""
    if not re.fullmatch(rb'[0-9]+', data.strip()):
        raise ValueError(f'Expected decimal .cls bytes, found {data[:32]!r}')
    label = int(data)
    if not 0 <= label < classes:
        raise ValueError(f'Label {label} outside [0, {classes - 1}]')
    return label


def inspect_shard(path: Path, classes: int) -> bool:
    """Show a small header and label preview before any images are written."""
    names = []
    with tarfile.open(path, 'r:') as archive:
        for member in archive:
            if len(names) < 4:
                names.append(member.name)
            if member.name.lower().endswith('.cls'):
                if not member.isfile() or member.issparse():
                    raise ValueError(f'Invalid label member {member.name!r}')
                data = archive.extractfile(member).read(65)
                print(f'{path.name}: {names!r}, {member.name}={data!r}', flush=True)
                read_label(data, classes)
                return True
    return False


def process_shard(
        job: tuple,
        paths: dict,
        synsets: list[str],
        args: argparse.Namespace,
        decode: bool,
) -> tuple:
    """Index one shard, then read one JPEG at a time in archive order."""
    split, index, path = job
    files, errors = {}, []
    images, labels = {}, {}
    written = skipped = 0
    try:
        with tarfile.open(path, 'r:') as archive:
            for member in archive:
                match = re.fullmatch(r'([A-Za-z0-9_-]+)\.(jpg|jpeg|cls)', member.name, re.I)
                if not match or not member.isfile() or member.issparse():
                    raise ValueError(f'Unsafe or unexpected member {member.name!r}')
                key, ext = match.groups()
                is_label = ext.lower() == 'cls'
                table = labels if is_label else images
                if key in table:
                    errors.append(('duplicate_sample_keys', f'{path.name}/{key}'))
                    continue
                table[key] = member
                if is_label:
                    data = archive.extractfile(member).read(65)
                    try:
                        if member.size > 64:
                            raise ValueError('Oversized .cls')
                        labels[key] = read_label(data, len(synsets))
                    except ValueError as exc:
                        errors.append(('invalid_labels', f'{path.name}/{key}: {exc}'))
            for key in images.keys() - labels.keys():
                errors.append(('missing_labels', f'{path.name}/{key}'))
            for key in labels.keys() - images.keys():
                errors.append(('missing_files', f'{path.name}/{key}.jpg'))
            if not images:
                errors.append(('errors', f'Empty shard {path.name}'))
            if errors:
                return files, errors, written, skipped

            for key, member in images.items():
                synset = synsets[labels[key]]
                name = f'{split}-{index:04d}-{key}.jpg'
                rel = Path(split, synset, name)
                dest = child(paths[split], str(Path(synset, name)))
                files[rel] = member.size
                if member.size > 128 * 1024 ** 2:
                    raise ValueError(f'Oversized JPEG {member.name}')
                data = archive.extractfile(member).read()
                try:
                    with Image.open(io.BytesIO(data), formats=['JPEG']) as image:
                        if decode:
                            image.load()
                        else:
                            image.verify()
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                    errors.append(('corrupted_images', f'{path.name}/{member.name}'))
                    continue

                exists = dest.exists()
                if exists:
                    if not dest.is_file():
                        raise ValueError(f'Unexpected output type {rel}')
                    same = dest.stat().st_size == len(data) and dest.read_bytes() == data
                    if same and not args.overwrite:
                        skipped += 1
                        continue
                    if not same and not args.overwrite:
                        errors.append(('corrupted_images', f'{rel} differs from source, use --overwrite'))
                        continue
                if args.verify_only and not exists:
                    errors.append(('missing_files', str(rel)))
                elif not args.dry_run and not args.verify_only:
                    atomic_write(dest, data, replace=args.overwrite)
                    if dest.read_bytes() != data:
                        errors.append(('corrupted_images', str(rel)))
                    written += 1
    except (OSError, tarfile.TarError, ValueError) as exc:
        errors.append(('errors', f'{path.name}: {exc}'))
    return files, errors, written, skipped


def test_loader(paths: dict, mapping: dict, config: dict) -> dict:
    """Check one deterministic CPU batch per split."""
    import torch
    from torchvision import datasets, transforms

    size = config['image_size']
    transform = transforms.Compose([
        transforms.Resize(round(size / 0.875)), transforms.CenterCrop(size), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    result = {}
    for split in SPLITS:
        dataset = datasets.ImageFolder(paths[split], transform=transform)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=config['batch_size'], num_workers=config['num_workers'], shuffle=False,
        )
        x, y = next(iter(loader))
        if (dataset.class_to_idx != mapping or x.shape != (len(y), 3, size, size)
                or x.dtype != torch.float32 or y.dtype != torch.int64 or not torch.isfinite(x).all()
                or y.min() < 0 or y.max() >= len(mapping)):
            raise ValueError(f'Invalid {split} batch or class mapping')
        result[split] = dict(shape=list(x.shape), status='passed')
    return result


def run(args: argparse.Namespace) -> int:
    start = time.monotonic()
    config = args.config.resolve()
    cfg = yaml.safe_load(config.read_text())
    ds, prep = cfg['dataset'], cfg['preparation']
    expected, source = ds['expected'], ds['source']
    root = (config.parent / cfg['paths']['dataset_root']).resolve()
    paths = {k: child(root, ds['directories'][k]) for k in ('raw', *SPLITS, 'metadata')}
    for k, path in paths.items():
        if any(other == path or other in path.parents for key, other in paths.items() if key != k):
            raise ValueError('Dataset directories must be disjoint')
    counts = child(paths['raw'], source['counts_file'])
    print('config', config, '\nrepo_root', (config.parent / cfg['paths']['repo_root']).resolve())
    print('dataset_root', root)
    for k, path in paths.items():
        print(k, path)
    print('counts_file', counts, flush=True)
    workers = args.workers if args.workers is not None else prep['num_workers']
    if workers < 1 or prep['preserve_original_images'] is not True:
        raise ValueError('Positive workers and original image preservation are required')
    writing = not (args.dry_run or args.verify_only)
    args.overwrite = writing and (args.overwrite or (prep['overwrite'] and not args.resume))
    actual = {}
    report = dict(status='failed', expected=expected, actual=actual, missing_files=[], missing_labels=[],
                  invalid_labels=[], corrupted_images=[], duplicate_sample_keys=[], errors=[],
                  class_mapping_consistent=None, loader=None, full_decode=prep['verify_images'])
    total = written = skipped = size = 0
    try:
        if not counts.is_file():
            report['missing_files'].append(source['counts_file'])
            raise ValueError('Missing source metadata')
        metadata = json.loads(counts.read_text())
        synsets = metadata['synsets']
        classes = ds['num_classes']
        if (not isinstance(synsets, list) or len(synsets) != classes or len(set(synsets)) != classes
                or not all(re.fullmatch(r'n[0-9]{8}', s) for s in synsets)):
            raise ValueError('Invalid or duplicate WordNet synsets')
        actual['num_classes'] = len(synsets)
        print('Metadata fields', list(metadata), 'subset', metadata.get('subset_standard'), 'classes', classes)
        mapping = {s: i for i, s in enumerate(synsets)}
        report['class_mapping_consistent'] = sorted(synsets) == synsets
        if not report['class_mapping_consistent']:
            raise ValueError('counts.json order differs from ImageFolder: ' + str([
                (i, s, ordered) for i, (s, ordered) in enumerate(zip(synsets, sorted(synsets))) if s != ordered
            ]))
        shards = []
        seen = set()
        for split in SPLITS:
            pattern = source[split + '_pattern']
            if Path(pattern).name != pattern:
                raise ValueError('Shard pattern must be a basename')
            indices = set()
            for path in sorted(paths['raw'].glob(pattern)):
                match = re.search(r'([0-9]+)\.tar$', path.name)
                if not match or path.is_symlink() or not path.is_file() or path in seen:
                    raise ValueError(f'Invalid shard {path.name}')
                index = int(match[1])
                if index in indices:
                    raise ValueError(f'Duplicate {split} shard index {index}')
                indices.add(index)
                seen.add(path)
                shards.append((split, index, path))
            actual[split + '_shards'] = len(indices)
            required = set(range(expected[split + '_shards']))
            if indices != required:
                report['missing_files'].extend(f'{split} shard {i}' for i in sorted(required - indices))
                raise ValueError(f'Invalid {split} shard indices, extra {sorted(indices - required)}')
        check_space(paths, shards, expected, classes, writing)
        for split, index, path in shards:
            if index == 0:
                try:
                    if not inspect_shard(path, classes):
                        report['missing_labels'].append(f'No .cls member in {path.name}')
                except ValueError as exc:
                    report['invalid_labels'].append(f'{path.name}: {exc}')
        if report['missing_labels'] or report['invalid_labels']:
            raise ValueError('Expected ASCII decimal labels in both splits')
        files = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(process_shard, j, paths, synsets, args, prep['verify_images']) for j in shards]
            for future in tqdm(as_completed(jobs), total=len(jobs), unit='shard', disable=not prep['show_progress']):
                entries, errors, new, reused = future.result()
                files.update(entries)
                written += new
                skipped += reused
                for category, message in errors:
                    report[category].append(message)
        total, size = len(files), sum(files.values())
        per_class = {}
        for split in SPLITS:
            counts_by_class = Counter(p.parts[1] for p in files if p.parts[0] == split)
            per_class[split] = {s: counts_by_class[s] for s in synsets}
            actual[split + '_samples'] = sum(counts_by_class.values())
            actual[split + '_classes'] = len(counts_by_class)
            if actual[split + '_samples'] != expected[split + '_samples'] or set(counts_by_class) != set(synsets):
                report['errors'].append(f'Wrong {split} sample count or missing classes')
            if split == 'val':
                actual['val_samples_per_class'] = sorted(set(per_class[split].values()))
                if actual['val_samples_per_class'] != [expected['val_samples_per_class']]:
                    report['errors'].append('Wrong validation distribution')
            directory = paths[split]
            found = Counter()
            if directory.exists():
                for folder in directory.iterdir():
                    if folder.name not in mapping:
                        report['errors'].append(f'Unexpected directory {split}/{folder.name}')
                    for image in folder.iterdir():
                        rel = Path(split, folder.name, image.name)
                        if image.is_symlink() or not image.is_file():
                            raise ValueError(f'Unsafe output {rel}')
                        found[folder.name] += 1
                        if rel not in files:
                            report['errors'].append(f'Unexpected output {rel}')
            actual[split + '_output_images'] = sum(found.values())
            actual[split + '_output_classes'] = len(found)
            if not args.dry_run and found != counts_by_class:
                report['errors'].append(f'{split} output counts differ from source')
        if any(report[k] for k in ('missing_files', 'missing_labels', 'invalid_labels', 'corrupted_images',
                                  'duplicate_sample_keys', 'errors')):
            raise ValueError('Dataset integrity checks failed')
        if args.verify_only:
            for name, value in [('class_to_idx.json', mapping), ('idx_to_class.json', dict(enumerate(synsets)))]:
                saved = json.loads(child(paths['metadata'], name).read_text())
                if saved != {str(k): v for k, v in value.items()}:
                    report['class_mapping_consistent'] = False
                    raise ValueError(f'{name} differs from counts.json')
        if args.test_loader:
            report['loader'] = {'status': 'failed'}
            report['loader'] = test_loader(paths, mapping, cfg['validation'])
        elapsed = time.monotonic() - start
        if writing:
            save_json(paths['metadata'], 'class_to_idx.json', mapping)
            save_json(paths['metadata'], 'idx_to_class.json', dict(enumerate(synsets)))
            save_json(paths['metadata'], 'dataset_stats.json', dict(
                name=ds['name'], variant=ds['variant'], **actual, per_class=per_class, class_to_idx=mapping,
                total_size_bytes=size, processing_seconds=elapsed, images_per_second=total / elapsed,
            ))
        report['status'] = 'passed'
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, tarfile.TarError) as exc:
        report['errors'].append(str(exc))
    for key, values in report.items():
        if isinstance(values, list):
            report[key] = [v.replace(str(root), '<dataset>') for v in values]
    elapsed = time.monotonic() - start
    if writing and paths['raw'].is_dir():
        save_json(paths['metadata'], 'verification_report.json', report)
    print('Split     Shards   Source   Output')
    for split in SPLITS:
        print(f"{split:8} {actual.get(split + '_shards', '-'):>6} {actual.get(split + '_samples', '-'):>8} "
              f"{actual.get(split + '_output_images', '-'):>8}")
    print(f"{report['status']} | {written} written, {skipped} reused | {elapsed:.2f}s | {total / elapsed:.1f} img/s")
    for key, value in report.items():
        if isinstance(value, list) and value:
            print(key, len(value), value[:5], file=sys.stderr)
    if report['loader']:
        print('Loader', report['loader'])
    return int(report['status'] != 'passed')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Inspect all source pairs without writing')
    mode.add_argument('--verify-only', action='store_true', help='Compare all prepared files without writing')
    mode.add_argument('--resume', action='store_true', help='Reuse byte-identical files even if YAML enables overwrite')
    mode.add_argument('--overwrite', action='store_true', help='Replace only expected generated images')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--test-loader', action='store_true')
    args = parser.parse_args()
    if args.dry_run and args.test_loader:
        parser.error('--test-loader requires prepared outputs')
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
