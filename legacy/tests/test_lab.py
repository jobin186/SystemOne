import unittest
from contract import canonical, loads, validate_template, evaluate, dump
from prepare import convert
from engine import read_rows

class Extraction(unittest.TestCase):
    def test_shape(self):
        t=validate_template({"guest":{"name":None,"phone":"Guest phone"},"room":None})
        self.assertEqual(canonical(t,{"room":"007","guest":{"phone":None,"name":"Anu"}})["room"],"007")
    def test_wrong_type_keys_and_duplicate(self):
        for result in ('{"phone":5}','{"phone":null,"room":"2"}','{}','{"phone":""}','{"phone":null,"phone":null}','{"phone":NaN}'):
            with self.subTest(result=result),self.assertRaises(ValueError):
                canonical({"phone":None},loads(result))
    def test_wrong_digit(self):
        item={"template":{"phone":None},"target":{"phone":"555-0104"},"prediction":'{"phone":"555-0105"}'}
        r=evaluate([item]);self.assertEqual((r["valid_json_and_shape"],r["document_exact"]),(1,0))
    def test_missing_fields(self):
        t,v=convert({"fields":[{"label":"PERSON","text":"Tina"},{"label":"PHONE","text":"00-0123"}]},0)
        self.assertEqual(v,{"name":"Tina","phone":"00-0123"})
        _,v=convert({"fields":[{"label":"PERSON","text":"Tina"}]},0)
        self.assertIsNone(v["phone"])
    def test_ambiguity(self):
        _,v=convert({"fields":[{"label":"PHONE","text":"555-0102"},{"label":"PHONE","text":"555-0110"}]},0)
        self.assertIsNone(v["phone"])
    def test_varied_fields(self):
        t,_=convert({"fields":"[]"},2);self.assertEqual(set(t),{"name","phone","email","address"})
    def test_fixture_refs(self):
        self.assertEqual(len(read_rows("examples","test")),3)
    def test_null_metric(self):
        e=evaluate([{"template":{"name":None},"target":{"name":None},"prediction":'{"name":"guess"}'}])
        self.assertEqual(e["false_fills_on_null"],{"count":1,"total_null":1})
