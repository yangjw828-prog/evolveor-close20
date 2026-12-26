import re,sys
n=ex=0;rows=[]
for l in open(sys.argv[1]):
    m=re.match(r'(\d+)s t (\d+) par (-?\d+) \(nodes (\d+), shared (\d+)\) root-gain ([\d.-]+) inc-excess ([\d.-]+) (\w+) nodes (\d+) ctx (\d+) leaves (\d+) time ([\d.]+) \|(.*?)\|',l)
    if m:rows.append(m.groups())
    if 'ROOT' in l:print(l.strip())
print('done',len(rows),'exact',sum(r[7]=='EXACT' for r in rows))
for r in rows:
    if r[7]!='EXACT' or len(sys.argv)>2:print('t%s size %s gain %s exc %s %s ctx %s lv %s %ss |%s'%(r[1],r[3],r[5],r[6],r[7][0],r[9],r[10],r[11],r[12][-60:]))
