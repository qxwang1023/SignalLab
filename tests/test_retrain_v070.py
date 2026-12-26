"""Exercise isolated 0.7 replay without treating a reused record as newly trained."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import retrain_v070 as reproduction


class LegacyReplay(unittest.TestCase):
    def setUp(self):
        (ROOT/".tmp").mkdir(exist_ok=True)
        work=tempfile.TemporaryDirectory(dir=ROOT/".tmp")
        self.addCleanup(work.cleanup)
        self.folder=Path(work.name)
        self.run_dir=self.folder/"043"
        shutil.copytree(ROOT/"runs/043",self.run_dir)

    def test_cannot_run_on_archives_or_unrelated_outputs(self):
        for target in (ROOT,ROOT/"runs",ROOT/"versions",ROOT/".tmp",self.folder):
            with self.assertRaises(ValueError):
                reproduction.replay(target,["043"])
        with self.assertRaises(ValueError):
            reproduction.replay(self.folder,["043","043"],resume=True)

    def test_resume_reports_existing_count_separately(self):
        output=io.StringIO()
        with patch.object(reproduction.subprocess,"run") as fake,redirect_stdout(output):
            self.assertTrue(reproduction.replay(self.folder,["043"],resume=True))
        self.assertIn("40 checked, 0 newly trained",output.getvalue())
        proof=json.loads((self.folder/"043.proof.json").read_bytes())
        self.assertEqual((proof["existing"],proof["new"]),(40,0))
        fake.assert_not_called()

    def test_tampering_before_resume_is_rejected(self):
        path=self.run_dir/"results.json"
        data=json.loads(path.read_bytes())
        records=data["records"]
        first,second=list(records)[:2]
        self.assertNotEqual(records[first],records[second])
        records[first],records[second]=records[second],records[first]
        path.write_text(json.dumps(data),encoding="utf8")
        with patch.object(reproduction.subprocess,"run") as fake,self.assertRaises(ValueError):
            reproduction.replay(self.folder,["043"],resume=True)
        fake.assert_not_called()

    def _first_committed(self):
        from study_archive import file_digest
        path=self.run_dir/"results.json"
        data=json.loads(path.read_bytes())
        data["records"]=dict(list(data["records"].items())[:1])
        path.write_text(json.dumps(data),encoding="utf8")
        mf=self.run_dir/"run_manifest.json"
        doc=json.loads(mf.read_bytes())
        doc["runnerLfSha256"]=file_digest(ROOT/"scripts/run_y13b_confirm.py")
        doc["coreLfSha256"]=file_digest(ROOT/"scripts/signallab_py.py")
        mf.write_text(json.dumps(doc),encoding="utf8")
        staged=self.run_dir/"results.json.tmp.1"
        staged.write_text("uncommitted",encoding="utf8")
        return reproduction.subprocess.CalledProcessError(
            1,"runner",stderr=f"os.replace(tmp, path)\nPermissionError: [WinError 5] {str(staged)!r} -> {str(path)!r}\n")

    def test_interrupted_write_only_uses_valid_committed_rows(self):
        exc=self._first_committed()
        def complete(cmd,**kw):
            self.assertIn("--resume",cmd)
            if run.call_count==1:
                raise exc
            shutil.copyfile(ROOT/"runs/043/results.json",self.run_dir/"results.json")
            return reproduction.subprocess.CompletedProcess(cmd,0)
        output=io.StringIO()
        with patch.object(reproduction.subprocess,"run",side_effect=complete) as run, redirect_stdout(output), redirect_stderr(output):
            self.assertTrue(reproduction.replay(self.folder,["043"],resume=True))
        self.assertEqual(run.call_count,2)
        self.assertIn("Revalidated 1 committed rows",output.getvalue())
        self.assertEqual((self.run_dir/"results.json.tmp.1").read_text(encoding="utf8"),"uncommitted")

    def test_persistent_and_unrelated_errors_are_not_swallowed(self):
        exc=self._first_committed()
        for error,attempts in [(exc,3),(reproduction.subprocess.CalledProcessError(1,"runner",stderr="other"),1)]:
            with patch.object(reproduction.subprocess,"run",side_effect=error) as run, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(reproduction.subprocess.CalledProcessError):
                reproduction.replay(self.folder,["043"],resume=True)
            self.assertEqual(run.call_count,attempts)

    def test_corrupted_committed_file_aborts_retry(self):
        exc=self._first_committed()
        def fail(*a,**kw):
            (self.run_dir/"results.json").write_text("{}",encoding="utf8")
            raise exc
        with patch.object(reproduction.subprocess,"run",side_effect=fail) as run, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(ValueError):
            reproduction.replay(self.folder,["043"],resume=True)
        self.assertEqual(run.call_count,1)

    def test_unusable_batch_does_not_loop(self):
        with patch.object(reproduction.subprocess,"run") as fake,self.assertRaisesRegex(ValueError,"Cannot load.*run_manifest"):
            reproduction.replay(self.folder,["031"],resume=True)
        fake.assert_called_once()
        args=fake.call_args.args[0]
        self.assertEqual(Path(args[args.index("--out")+1]).parent,self.folder)
        self.assertNotIn("--resume",args)


if __name__=="__main__":
    unittest.main()
