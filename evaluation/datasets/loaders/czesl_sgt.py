"""Streaming CzeSL-SGT Release 2 XML loader (documented layout)."""
from pathlib import Path
from typing import Iterator
import warnings
import xml.etree.ElementTree as ET
from ..schema import Edit, Reference, LearnerSentence, nfc


def local_name(tag: str) -> str:
    return tag.rsplit('}', 1)[-1]


def load_czesl_sgt(path: str | Path) -> Iterator[LearnerSentence]:
    path = Path(path)
    stack = []
    documents = []
    document_counter = 0
    count = 0
    for event, elem in ET.iterparse(path, events=('start','end')):
        tag = local_name(elem.tag)
        if event == 'start':
            stack.append(elem)
            if tag in {'div','doc'} and (
                't_id' in elem.attrib or 's_id' in elem.attrib or not documents
            ):
                document_counter += 1
                documents.append((elem, dict(elem.attrib), document_counter, 0))
            continue
        parent = stack[-2] if len(stack) > 1 else None
        if tag in {'s','sentence'}:
            if not documents:
                raise ValueError('Sentence outside documented div/doc structure')
            doc, meta, index, sentence_no = documents[-1]
            sentence_no += 1
            documents[-1] = (doc, meta, index, sentence_no)
            tokens, corrected, edits, annotations = [], [], [], []
            for word in elem.iter():
                if local_name(word.tag) != 'word':
                    continue
                original = nfc(''.join(word.itertext()).strip())
                if not original:
                    raise ValueError(f'Empty word in document {index}, sentence {sentence_no}')
                attrs = {k: nfc(v) for k,v in word.attrib.items()}
                replacement = attrs.get('word1', original).split()
                categories = [c.strip() for c in attrs.get('err','').split('|') if c.strip()]
                i = len(tokens)
                tokens.append(original)
                corrected.extend(replacement)
                annotations.append(attrs)
                if replacement != [original] or categories or attrs.get('gs'):
                    edits.append(Edit(i, i+1, [original], replacement, categories, attrs.get('gs') or None))
            if not tokens:
                if "".join(elem.itertext()).strip():
                    raise ValueError(
                        f"Non-empty sentence without word elements "
                        f"in document {index}, sentence {sentence_no}: "
                        f"{ET.tostring(elem, encoding='unicode')}"
                    )

                warnings.warn(
                    f"Skipping empty sentence in document "
                    f"{index}, sentence {sentence_no}",
                    RuntimeWarning,
                )

                if parent is not None:
                    parent.remove(elem)

                elem.clear()
                stack.pop()
                continue
            doc_id = meta.get('t_id') or f'{path.stem}:doc:{index}'
            sid = elem.get('id') or str(sentence_no)
            count += 1
            yield LearnerSentence(
                id=f'czesl-sgt:{doc_id}:s:{sid}', source='czesl-sgt',
                annotation_type='automatic', tokens=tokens, document_id=doc_id,
                sentence_id=sid, references=[Reference('automatic', edits, corrected)],
                source_file=path.name, author_id=meta.get('s_id') or None,
                native_language=meta.get('s_L1') or None,
                language_group=meta.get('s_L1_group') or None,
                cefr_level=meta.get('s_cz_CEF') or meta.get('s_cz_SER') or None,
                token_annotations=annotations,
            )
            if parent is not None:
                parent.remove(elem)
            elem.clear()
        if documents and documents[-1][0] is elem:
            documents.pop()
            if parent is not None:
                parent.remove(elem)
            elem.clear()
        stack.pop()
    if not count:
        raise ValueError('No sentences found; inspect the XML structure before adapting the loader')
