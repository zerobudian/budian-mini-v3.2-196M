from join import setup,runpy
from model import Net
setup(False)
from varvision import install
install()
Net.fused_embedding=True
runpy.run_path('train_paired.py',run_name='__main__')
