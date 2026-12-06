import json, unittest, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from jsonschema.exceptions import SchemaError
from sob_contract import *
from prepare_sob import prepare
from benchmark_api import benchmark

row=read_jsonl("examples/invoice.jsonl")[0]
gold=row["reference"]

class Contract(unittest.TestCase):
    def test_types(self):
        self.assertEqual(validate(row["json_schema"],gold),gold)
        with self.assertRaises(ValueError):validate(row["json_schema"],{**gold,"total":"25"})
        with self.assertRaises(ValueError):validate(row["json_schema"],{**gold,"line_items":"Paper"})
        with self.assertRaises(ValueError):validate(row["json_schema"],{**gold,"line_items":[{"description":"Paper","quantity":True,"unit_price":1}]})
    def test_strict_json(self):
        for x in ('{"a":1,"a":2}','{"a":NaN}','text {"a":1}'):
            with self.subTest(x=x),self.assertRaises(ValueError):loads(x)
    def test_remote_ref_blocked(self):
        with self.assertRaises(ValueError):schema_validator({"$ref":"https://example.com/schema"})
        validate({"$ref":"#/definitions/Foo","definitions":{"Foo":{"type":"number"}}},1)
    def test_bad_schema(self):
        with self.assertRaises(SchemaError):schema_validator({"type":"not-a-type"})
    def test_shape_and_wrong_value(self):
        good=response(row,"test",dump(gold),.1)
        bad=response(row,"test",dump({**gold,"invoice_number":"EX-0028"}),.2)
        timeout=response(row,"test",None,.3,"Timeout")
        summary=diagnostic([good,bad,timeout])
        self.assertEqual((summary["schema_pass"],summary["exact_document"],summary["failed_requests"]),(2,1,1))
        self.assertEqual(summary["p95_seconds"],.3)
        self.assertFalse(equal(True,1))
        self.assertEqual(set(good),{"metadata","input","output","timing","error"})
        self.assertEqual(good["output"]["ground_truth"],gold)
    def test_split_preparation(self):
        def fake(repo,config,split,streaming):
            self.assertTrue(streaming)
            yield {**row,"record_id":config+split,"json_schema":dump(row["json_schema"]),
                   "validated_output":dump(gold),"ground_truth":dump({**gold,"total":999})}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);splits=prepare(p,["text","image","audio"],True,1,fake)
            self.assertEqual(read_jsonl(p/"train.jsonl")[0]["reference"],gold)
            self.assertEqual([r["modality"] for r in splits["train"]],["text"])
            self.assertEqual(read_jsonl(p/"image_holdout.jsonl")[0]["split"],"image_holdout")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):prepare(Path(d),["image"],False,1,fake)
        with tempfile.TemporaryDirectory() as d:
            def duplicated(*args,**kw):
                yield {**row,"validated_output":gold}
            with self.assertRaises(ValueError):prepare(Path(d),["text"],False,1,duplicated)

    def test_schema_invalid_published_reference(self):
        invalid={**gold,"total":"25"}

        def fake(repo,config,split,streaming):
            yield {**row,"record_id":split+"-invalid","validated_output":dump(invalid),
                   "ground_truth":dump(gold)}
            yield {**row,"record_id":split+"-valid","validated_output":dump(gold)}

        with tempfile.TemporaryDirectory() as d:
            splits=prepare(Path(d),["text"],False,1,fake)
            self.assertEqual([r["record_id"] for r in splits["train"]],["train-valid"])
            self.assertEqual([r["reference"] for r in splits["validation"]],[invalid])

class Api(unittest.TestCase):
    def test_end_to_end_mock(self):
        calls=[]
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append((self.path,loads(self.rfile.read(int(self.headers["Content-Length"]))),self.headers.get("Authorization")))
                if len(calls)==2:
                    self.send_error(503);return
                self.send_response(200);self.end_headers()
                self.wfile.write(dump({"choices":[{"message":{"content":dump(gold)},"finish_reason":"stop"}],
                                       "usage":{"prompt_tokens":123}}).encode())
            def log_message(self,*a):pass
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        th=threading.Thread(target=server.serve_forever,daemon=True);th.start()
        try:
            base=f"http://127.0.0.1:{server.server_port}/v1"
            rs=list(benchmark([row,{**row,"image":"invoice.png"}],base,"mock",100,True,Path("examples"),"mock_token"))
            self.assertEqual(calls[0][0],"/v1/chat/completions")
            self.assertEqual(calls[0][1]["response_format"]["json_schema"]["schema"],row["json_schema"])
            self.assertEqual(calls[0][2],"Bearer mock_token")
            self.assertTrue(calls[1][1]["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(rs[0]["timing"]["input_tokens"],123)
            self.assertEqual(rs[1]["error"],"HTTP 503")
            self.assertEqual(diagnostic(rs)["exact_document"],1)
        finally:
            server.shutdown();server.server_close();th.join()
    def test_block_insecure_external(self):
        with self.assertRaises(ValueError):
            list(benchmark([row],"http://example.com/v1","mock",50,False,Path(".")))

class LongProbe(unittest.TestCase):
    def test_target_positions_and_size(self):
        from make_long_probe import make_probe
        rows=[make_probe(512,x,lambda s:len(s.split())) for x in ("start","middle","end")]
        locations=[r["context"].index("INVOICE RECORD")/len(r["context"]) for r in rows]
        self.assertLess(locations[0],.1);self.assertAlmostEqual(locations[1],.5,delta=.05)
        self.assertGreater(locations[2],.9)
        self.assertTrue(all(480<=r["prompt_tokens_excluding_chat_overhead"]<=512 for r in rows))
        self.assertEqual(len({r["reference"]["invoice_number"] for r in rows}),3)

if __name__=="__main__":
    unittest.main()
