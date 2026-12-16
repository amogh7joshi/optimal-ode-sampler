import re,sys
pat=re.compile(sys.argv[1]); w=int(sys.argv[2]); mx=int(sys.argv[3])
for f in sys.argv[4:]:
    t=open(f,errors='replace').read(); print('===',f,len(t)); n=0
    for m in pat.finditer(t):
        print('  ..',t[max(0,m.start()-w):m.end()+w].replace('\n',' | ')); n+=1
        if n>=mx: break
