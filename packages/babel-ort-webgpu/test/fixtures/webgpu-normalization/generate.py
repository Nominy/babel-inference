import argparse,json,hashlib
from pathlib import Path
import numpy as np
import onnx
from onnx import helper,numpy_helper,TensorProto
p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
manifest=[]
for width in (1,3,6,64,256,768):
 for dtype,name,proto in ((np.float32,'float32',TensorProto.FLOAT),(np.float16,'float16',TensorProto.FLOAT16)):
  rows=[];labels=[]
  for value in (0,.001,1.01,3.01,10.01,30.03,100.1,300.3,1000.1,10000,60000):
   rows.append(np.full(width,value,dtype=dtype));labels.append({'kind':'constant','value':float(dtype(value))})
  for offset in (0,10,100,1000,10000):
   rows.append(np.asarray(offset+((np.arange(width)%5)-2)*.001,dtype=dtype));labels.append({'kind':'low-variance','offset':offset})
  rows.append(np.asarray([60000 if i%2 else 59968 for i in range(width)],dtype=dtype));labels.append({'kind':'large-near-constant'})
  rows.append(np.asarray([1 if i%2 else -1 for i in range(width)],dtype=dtype));labels.append({'kind':'ordinary'})
  data=np.stack(rows);values=data.astype(np.float64);centered=values-values.mean(axis=1,keepdims=True);reference=(centered/np.sqrt(np.mean(centered*centered,axis=1,keepdims=True)+1e-5)).astype(dtype)
  case=f'{name}-{width}'
  graph=helper.make_graph([helper.make_node('LayerNormalization',['x','scale','bias'],['y'],name='numeric-layernorm',axis=-1,epsilon=1e-5)],case,[helper.make_tensor_value_info('x',proto,list(data.shape))],[helper.make_tensor_value_info('y',proto,list(data.shape))],[numpy_helper.from_array(np.ones(width,dtype=dtype),'scale'),numpy_helper.from_array(np.zeros(width,dtype=dtype),'bias')])
  model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)],ir_version=8);onnx.checker.check_model(model);onnx.save(model,a.out/(case+'.onnx'))
  (a.out/(case+'.bin')).write_bytes(data.tobytes());(a.out/(case+'-expected.bin')).write_bytes(reference.tobytes())
  manifest.append({'id':case,'dtype':name,'shape':list(data.shape),'labels':labels,'files':{suffix:hashlib.sha256((a.out/(case+suffix)).read_bytes()).hexdigest() for suffix in ('.onnx','.bin','-expected.bin')}})
(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'models':len(manifest),'rowsPerModel':len(labels),'output':str(a.out)}))
