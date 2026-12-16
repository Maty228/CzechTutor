"""Streaming loader for the documented AKCES-GEC M2 layout."""
from collections import defaultdict
from pathlib import Path
from typing import Iterator
from ..schema import Edit, Reference, LearnerSentence, apply_edits, nfc


def load_akces_gec(path: str | Path) -> Iterator[LearnerSentence]:
    path = Path(path)
    parts = path.name.split('.')
    if len(parts) != 3 or parts[-1] != 'm2':
        raise ValueError('Expected a file named split.subset.m2')
    split, subset, _ = parts
    if split not in {'train', 'dev', 'test'} or subset not in {'all','c','cs','cn','r'}:
        raise ValueError(f'Unknown AKCES-GEC file: {path.name}')
    group = {'cs': 'Slavic', 'cn': 'non-Slavic'}.get(subset)
    tokens = None
    raw = None
    annotations = defaultdict(list)
    noops = set()
    document = paragraph = sentence = 1
    blanks = 0
    seen = False

    def record():
        doc_id = f'{path.stem}:doc:{document}'
        sid = str(sentence)
        refs = []
        # A sentence with no A lines still has an implicit unchanged reference.
        for annotator in sorted(annotations or {'0': []}):
            edits = annotations.get(annotator, [])
            if annotator in noops and edits:
                raise ValueError('Annotator has both noop and real edits')
            refs.append(Reference(annotator, edits, apply_edits(tokens, edits)))
        return LearnerSentence(
            id=f'akces-gec:{doc_id}:s:{sid}', source='akces-gec',
            annotation_type='manual', tokens=tokens, document_id=doc_id,
            sentence_id=sid, references=refs, source_file=path.name,
            paragraph_id=str(paragraph), language_group=group, split=split,
            source_text=raw,
        )

    with path.open(encoding='utf-8-sig') as file:
        for line_no, line in enumerate(file, 1):
            line = line.rstrip('\r\n')
            if not line.strip():
                if tokens is not None:
                    yield record()
                    tokens = None
                    annotations = defaultdict(list)
                    noops = set()
                if seen:
                    blanks += 1
                continue
            if line.startswith('S '):
                if tokens is not None:
                    raise ValueError(f'{path}:{line_no}: missing sentence separator')
                if seen:
                    if blanks >= 3:
                        document += 1
                        paragraph = sentence = 1
                    else:
                        sentence += 1
                        if blanks == 2:
                            paragraph += 1
                raw = line[2:]
                tokens = nfc(raw).split()
                if not tokens:
                    raise ValueError(f'{path}:{line_no}: empty sentence')
                seen = True
                blanks = 0
            elif line.startswith('A '):
                if tokens is None:
                    raise ValueError(f'{path}:{line_no}: edit without sentence')
                fields = line[2:].split('|||')
                if len(fields) != 6:
                    raise ValueError(f'{path}:{line_no}: expected six M2 fields')
                span, category, replacement, _, _, annotator = fields
                start, end = map(int, span.split())
                annotator = annotator.strip()
                if not annotator:
                    raise ValueError(f'{path}:{line_no}: empty annotator ID')
                edits = annotations[annotator]
                if (start, end) == (-1, -1) and category.lower() == 'noop':
                    noops.add(annotator)
                    continue
                if not 0 <= start <= end <= len(tokens):
                    raise ValueError(f'{path}:{line_no}: invalid edit span {span}')
                edits.append(Edit(start, end, tokens[start:end],
                    [] if replacement.strip() == '-NONE-' else nfc(replacement).split(),
                    [c.strip() for c in category.split(',') if c.strip()]))
            else:
                raise ValueError(f'{path}:{line_no}: unknown M2 line')
    if tokens is not None:
        yield record()


def foreign_files(root: str | Path, splits=('train','dev','test')) -> Iterator[Path]:
    """Select nonoverlapping foreign-learner files, preferring group metadata."""
    root = Path(root)
    for split in splits:
        if split not in {'train', 'dev', 'test'}:
            raise ValueError(f'Unknown split: {split}')
        folder = root / split
        groups = [folder / f'{split}.{suffix}.m2' for suffix in ('cs','cn')]
        combined = folder / f'{split}.c.m2'
        if all(p.is_file() for p in groups):
            yield from groups
        elif combined.is_file():
            yield combined
        else:
            raise FileNotFoundError(f'No complete foreign subset in {folder}')
