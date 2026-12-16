import json
from pathlib import Path
import tempfile
import unittest

from evaluation.analyse_dataset import analyse, canonical, evidence
from evaluation.datasets.loaders import load_czesl_sgt, load_akces_gec


class DatasetAnalysisTests(unittest.TestCase):
    def test_analysis_on_loader_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            xml = root/'corpus.xml'
            xml.write_text('''<corpus><div t_id="d1" s_id="a1" s_L1="en" s_cz_CEF="A2"><s id="1"><word>Jdu</word><word>do</word><word tag="X@-------------" word1="obchodu" err="Other" gs="S">shopa</word><word>.</word></s><s id="2"><word tag="X@-------------">XXX</word></s></div></corpus>''',encoding='utf-8')
            m2 = root/'dev.cs.m2'
            m2.write_text('S Jdu do shopa .\nA 2 3|||fwNC,flex|||obchodu|||REQUIRED|||-NONE-|||0\nA 2 3|||fwNC|||obchodu|||REQUIRED|||-NONE-|||1\n\nS Ahoj .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n',encoding='utf-8')
            sgt = root/'czesl-sgt.jsonl'
            gec = root/'akces-gec-dev.jsonl'
            test = root/'akces-gec-test.jsonl'
            for path, data in [(sgt,load_czesl_sgt(xml)), (gec,load_akces_gec(m2))]:
                path.write_text(''.join(json.dumps(r.to_dict(),ensure_ascii=False)+'\n' for r in data),encoding='utf-8')
            # Synthetic test record is not exported by default.
            r = json.loads(gec.read_text().splitlines()[0]); r['split']='test'; r['id']='test:1'
            test.write_text(json.dumps(r)+'\n')
            out = root/'out'
            report = analyse([sgt,gec,test],out)
            a,b = (report['datasets'][name] for name in ('czesl-sgt','akces-gec-dev'))
            self.assertEqual(a['counts']['candidate_sentences'],1)
            self.assertEqual(a['metadata_sentence_counts']['native_language'],{'en':2})
            self.assertEqual(b['category_occurrences_across_references']['fwNC'],2)
            self.assertEqual(b['category_sentence_counts_any_reference']['fwNC'],1)
            self.assertEqual(b['counts']['sentences_without_annotated_edits'],1)
            self.assertEqual(b['top_corrections_unique_within_sentence'][0]['count'],1)
            self.assertEqual(b['counts']['multi_reference_corrected_text_agreement'],1)
            self.assertEqual(b['counts']['multi_reference_exact_edit_agreement'],0)
            self.assertEqual(report['pairwise_surface_overlap'][0]['shared_surface_keys'],1)
            self.assertEqual((out/'akces-gec-test.candidates.jsonl').read_text(),'')
            self.assertTrue(report['datasets']['akces-gec-test']['test_details_withheld'])
            self.assertNotIn('top_corrections_unique_within_sentence',report['datasets']['akces-gec-test'])
            self.assertEqual(len((out/'heldout_surface_keys.jsonl').read_text().splitlines()),2)
            self.assertEqual(json.loads((out/'summary.json').read_text())['datasets']['czesl-sgt']['counts']['sentences'],2)
            analyse([test],out,include_test_candidates=True)
            self.assertEqual(len((out/'akces-gec-test.candidates.jsonl').read_text().splitlines()),1)

    def test_canonical_preserves_diacritics(self):
        self.assertEqual(canonical('  AHOJ  světe '),canonical('ahoj světe'))
        self.assertNotEqual(canonical('rada'),canonical('ráda'))

    def test_candidate_labels_not_gold(self):
        self.assertEqual(evidence({'source':'czesl-sgt','tokens':['XXX','QQQ','123'], 'token_annotations':[{'tag':'X@'}]*3}),[])

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'train.c.m2'; p.write_text('S Ahoj .\n')
            r = next(load_akces_gec(p)).to_dict()
            j = Path(d)/'data.jsonl'; j.write_text((json.dumps(r)+'\n')*2)
            with self.assertRaisesRegex(ValueError,'Duplicate ID'):
                analyse([j],Path(d)/'out')

    def test_foreign_word_label_variants(self):
        for label in ("fwNC", "fwNc", "fwnc"):
            record = {
                "source": "akces-gec",
                "references": [
                    {
                        "annotator_id": "0",
                        "edits": [
                            {
                                "start": 2,
                                "end": 3,
                                "original": ["shop"],
                                "replacement": ["obchodu"],
                                "categories": [label],
                            }
                        ],
                    }
                ],
            }

            candidates = evidence(record)

            self.assertEqual(len(candidates), 1)
            self.assertEqual(
                candidates[0]["reason"],
                "foreign_word",
            )

if __name__ == '__main__':
    unittest.main()
