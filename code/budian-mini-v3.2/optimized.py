import runpy
from fastblock import Block,fast
Block.forward=fast
runpy.run_path('train.py',run_name='__main__')
