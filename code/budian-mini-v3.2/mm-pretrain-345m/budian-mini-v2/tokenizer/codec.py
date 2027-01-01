import json,hashlib
from pathlib import Path
from tokenizers import Tokenizer
root=Path(__file__).parent
class Codec:
    def __init__(self):
        self.config=json.loads((root/'contract.json').read_text())
        data=(root/'tokenizer.json').read_bytes()
        if hashlib.sha256(data).hexdigest()!=self.config['sha256']:
            raise ValueError('Tokenizer checksum mismatch')
        self.t=Tokenizer.from_str(data.decode())
        self.ids=self.config['ids']
        if self.t.get_vocab_size()!=self.config['vocab_size'] or len(self.ids)!=64:
            raise ValueError('Vocabulary contract mismatch')
        for name,i in self.ids.items():
            if self.t.encode('<|'+name+'|>').ids!=[i]:raise ValueError(name)
        self.t.encode_special_tokens=True # treat literal strings as text
    def text(self,s):
        ids=self.t.encode(s).ids
        if any(i<64 for i in ids):raise ValueError('Unexpected control ID')
        return ids
    def document(self,s):
        ids=[1,13]+self.text(s)+[2]
        self.check_length(ids)
        return ids
    def check_length(self,ids):
        if len(ids)>self.config['model_max_length']:
            raise ValueError("Context limit exceeded. Split the sequence before encoding.")
    def chat(self,messages,patch_counts=(),generate=False,mode='auto',thresholds=None):
        if thresholds is None: thresholds=self.config.get("thresholds")
        ids=[1]
        labels=[-100]
        patches=iter(patch_counts)
        pending={}
        def put(seq,loss=False):
            ids.extend(seq)
            labels.extend(seq if loss else [-100]*len(seq))
        def prefix(level):
            if level not in ('low','auto','high','max'):raise ValueError(level)
            put([6,self.ids['think_'+level]])
        for m in messages:
            role=m['role']
            body=m['content']
            if role=='assistant':
                reason=self.text(m.get('reasoning_content') or '')
                level=m.get('think','auto')
                if thresholds and reason and 'think' not in m:
                    lo,hi=thresholds
                    level='low' if len(reason)<=lo else 'high' if len(reason)>=hi else 'auto'
                prefix(level)
                calls=m.get('tool_calls',[])
                supervise=bool(body or calls)
                if reason:put([11]+reason+[22],supervise)
                if body:put([12]+self.text(body),True)
                for c in calls:
                    key=c['id']
                    if key in pending:raise ValueError('Duplicate call')
                    pending[key]=len(pending)+1
                    payload=json.dumps(c['function'],ensure_ascii=False,separators=(',',':'))
                    put([20]+self.text(payload)+[21],True)
                put([7],supervise)
            elif role=='tool':
                ordinal=pending.pop(m['tool_call_id'])
                put([14]+self.text(str(ordinal))+[15]+self.text(body)+[7])
            elif role in ('user','system'):
                put([self.ids[role]])
                if role=='user' and body.startswith('<image>') and patch_counts:
                    count=next(patches,None)
                    if not isinstance(count,int) or count<1:raise ValueError('Missing visual features')
                    put([8]+[9]*count+[10])
                    body=body[7:]
                put(self.text(body)+[7])
            else:raise ValueError(role)
        if pending or next(patches,None) is not None:raise ValueError('Unmatched tools or images')
        if generate:prefix(mode)
        self.check_length(ids)
        return ids,labels
