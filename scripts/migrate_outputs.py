"""Move legacy training artifacts into parallel metrics and checkpoint trees."""
import argparse
import re
from pathlib import Path

CHECKPOINT = re.compile(r'(last|model_best|checkpoint-\d+|milestone-\d+|recovery-\d+(?:-\d+)?)\.pth\.tar')


def plan_moves(root: Path) -> dict[Path, Path]:
    """Collect and check all destinations before moving any files."""
    if not root.is_dir():
        raise ValueError(f'Output directory not found: {root}')
    moves = {}

    def add(source: Path, target: Path) -> None:
        if source.is_symlink() or not source.is_file():
            raise ValueError(f'Expected a regular file: {source}')
        for parent in target.parents:
            if parent == root:
                break
            if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                raise ValueError(f'Unsafe destination: {parent}')
        if target in moves or target.is_symlink() or (target.exists() and not source.samefile(target)):
            raise FileExistsError(f'Conflicting destination: {target}')
        moves[target] = source

    for folder in sorted(root.rglob('*')):
        relative = folder.relative_to(root)
        if relative.parts[0] in ('metrics', 'checkpoints', 'analysis') or not folder.is_dir() or folder.is_symlink():
            continue
        # A previous interrupted move may already have relocated the run's identifying files.
        if len(relative.parts) == 1:
            relative = Path('train') / relative
        metrics = root / 'metrics' / relative
        checkpoints = root / 'checkpoints' / relative
        if not any((d / f).is_file() for d in (folder, metrics) for f in ('args.yaml', 'summary.csv')):
            continue
        for file in sorted(folder.iterdir()):
            if file.name in ('args.yaml', 'train.log') or file.suffix == '.csv':
                add(file, metrics / file.name)
            elif CHECKPOINT.fullmatch(file.name):
                add(file, checkpoints / file.name)
        log = folder.with_name(folder.name + '.log')
        if log.exists():
            add(log, metrics / 'train.log')
    return moves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = args.output.resolve()
    try:
        moves = plan_moves(root)
        for target, source in moves.items():
            print(f'{source.relative_to(root)} -> {target.relative_to(root)}')
            if args.dry_run:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Link first for no-clobber semantics and preserve shared checkpoint inodes.
            if not target.exists():
                target.hardlink_to(source)
            if not source.samefile(target):
                raise FileExistsError(target)
            source.unlink()
        print(f'{len(moves)} files {"planned" if args.dry_run else "moved"}')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
