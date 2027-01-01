"""Analytic count for the v3.2 design described in ARCHITECTURE.md."""
import json
from pathlib import Path

config = json.loads(Path(__file__).with_name('config.json').read_text())
width = config['hidden_size']
kv = config['kv_heads'] * config['head_dim']
vision = config['vision']
loop = config['loop']
assert width == config['heads'] * config['head_dim']
assert config['heads'] % config['kv_heads'] == 0
assert config['tie_embeddings'] and not config['mtp']
block = 2*width*(width+kv) + 3*width*config['ffn_size'] + 2*width
v = vision['width']
f = vision['ffn_size']
patch = vision['patch']
assert v % vision['heads'] == 0
grid = (vision['resolution']//patch)**2
assert grid == vision['min_tokens']
vit_block = 4*v*v + 2*v*f + 9*v + f
router = loop['router_hidden']
counts = {
    'embedding': config['vocab_size'] * width,
    'knowledge': config['knowledge_layers'] * block,
    'reasoning': config['reasoning_layers'] * block,
    'decoder': config['decoder_layers'] * block,
    'vision': (3*patch**2+1+grid)*v + vision['layers']*vit_block + v*width + width,
    'router_steps_final_norm': (width+1)*router + router+1 + loop['max']*width + width,
}
depths = [config['knowledge_layers'] + config['decoder_layers'] +
          config['reasoning_layers']*loop[key] for key in ('min','max')]
print(json.dumps(dict(counts, total=sum(counts.values()), depth=depths), indent=2))
