from join import setup,runpy
from model import Net
setup(False)
Net.fused_embedding=True
runpy.run_path('train_tied.py',run_name='__main__')
