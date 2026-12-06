import tempfile
import unittest
from pathlib import Path
from prepare_sob import prepare
from sob_contract import read_jsonl

class DeduplicationTest(unittest.TestCase):
    def test_duplicate_validation_rows_do_not_consume_unique_row_limit(self):
        base = read_jsonl("examples/invoice.jsonl")[0]
        def fake(repo, config, split, streaming):
            ids = ["train-a", "train-b"] if split=="train" else ["val-a", "val-a", "val-b"]
            for record_id in ids:
                yield {**base, "record_id":record_id, "validated_output":base["reference"]}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            prepare(p, ["text"], False, 2, fake)
            self.assertEqual([r["record_id"] for r in read_jsonl(p/"validation.jsonl")], ["val-a","val-b"])

    def test_cross_split_record_still_fails_before_writing(self):
        base = read_jsonl("examples/invoice.jsonl")[0]
        def fake(*args, **kwargs):
            yield {**base, "validated_output":base["reference"]}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaisesRegex(ValueError, "train, validation"):
                prepare(p, ["text"], False, 2, fake)
            self.assertEqual(list(p.iterdir()), [])
