import random,json
from data import vision
images=[r for r in map(json.loads,open('manifests/image_index.jsonl')) if (r.get('ocr_text') or r.get('caption') or '').strip()]
random.Random(32).shuffle(images)
n=462459
bound=lambda i: i*((len(images)+7)//8)//n*8
for i in range(23500,26300):
 j=bound(i)
 if j==bound(i+1):continue
 lens=[len(vision(r)[0])-1 for r in images[j:j+8]]
 d=((max(lens)+127)//128)*128*len(lens)
 p=((sum(lens)+127)//128)*128
 if max(lens)>512 and p<=.7*d:print(i+1,j+8,p,d)
