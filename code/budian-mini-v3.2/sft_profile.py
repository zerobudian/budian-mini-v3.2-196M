from data import chat
import ast
root=ast.parse(open('train_update.py').read())
exec(compile(ast.Module([n for n in root.body if getattr(n,'name','')=='pieces'],[]),'train_update.py','exec'))
for name,rows in chat().items():
 samples=[x for row in rows for x in pieces(row)]
 lens=[len(ids)-1 for ids,_,_ in samples]
 print(name,len(samples),sum(lens),max(lens),sum(((n+127)//128)*128 for n in lens),sum(n>=6144 for n in lens), sum(n for n in lens if n>=6144))
