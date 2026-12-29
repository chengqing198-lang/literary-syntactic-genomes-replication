import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import verify_replication as v
import syntactic_genome_tokenizer as t
import extract_witness_features as e

class Replication(unittest.TestCase):
    def test_ql(self):
        import verify_ql_v1_1
        verify_ql_v1_1.main()

    def test_full(self):
        v.main()
    def test_english(self):
        def ids(s):
            tokens=t.TOKEN_RE.findall(s)
            return [t.tok_id(x,i,i>0 and tokens[i-1]==',') for i,x in enumerate(tokens)]
        self.assertEqual(ids("The cat and the dog."),ids("The fox and the cow."))
        self.assertEqual(len(t.CHANNELS_12),12)
        self.assertEqual(ids(",;:—().?"),list(range(1,9)))
    def test_chinese(self):
        v.tokenizer()
        x,y,z=[d['text'] for d in v.report('counterexample')]
        self.assertTrue((e.canonical(x)==e.canonical(y)).all())
        self.assertTrue((e.canonical(y)==e.canonical(z)).all())
        self.assertFalse((e.features(x,True)[1]==e.features(y,True)[1]).all())
