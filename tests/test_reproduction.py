import ast,json,sys,unittest,tempfile,zipfile,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_experiment import prepare_notebook
from verify_sources import ROOT,verify_sources
from fetch_assets import unpack

class ReproductionChecks(unittest.TestCase):
 def test_source_integrity_and_architecture_match(self):
  verify_sources()
  sources=[]
  for name,index in [('01_main_experiment.ipynb',7),('02_robustness_interpretability.ipynb',5)]:
   nb=json.loads((ROOT/'notebooks'/name).read_text(encoding='utf-8'))
   cls=next(n for n in ast.parse(''.join(nb['cells'][index]['source'])).body if isinstance(n,ast.ClassDef))
   sources.append(ast.dump(cls))
  self.assertEqual(*sources)
 def test_portable_paths_and_training_skip(self):
  with tempfile.TemporaryDirectory() as tmp:
   for mode in ['main','evaluate','robustness']:
    nb,_=prepare_notebook(mode,Path(tmp)/'signals',Path(tmp)/'outputs')
    code='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    self.assertNotIn('/root/autodl-tmp/AWCT_ABP',code)
    self.assertIn(str(Path(tmp)/'outputs').replace('\\','\\\\'),code)
    for c in nb['cells']:
     if c['cell_type']=='code':ast.parse(''.join(c['source']))
    if mode=='evaluate':self.assertNotIn('for epoch in range(1, CFG.epochs + 1)',code)
 def test_data_extraction_rejects_path_traversal(self):
  with tempfile.TemporaryDirectory() as tmp:
   base=Path(tmp);archive=base/'bad.zip'
   with zipfile.ZipFile(archive,'w') as zipped:
    zipped.writestr('DATA/ppg/../../escape.npy',b'x')
   with self.assertRaises(ValueError):unpack(archive,base/'destination')
   self.assertFalse((base/'escape.npy').exists())

if __name__=='__main__':unittest.main()
