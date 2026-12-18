"""Offline geometry probe. Does not change the production extractor or call AI."""
import argparse
import json
from pathlib import Path
from pypdf import PdfReader


def polygon_symbol(points):
    """Recognize only a closed orthogonal cross or horizontal rectangular bar."""
    if len(points)>1 and points[0]==points[-1]: points=points[:-1]
    if len(set(points))!=len(points): return None
    xs=sorted(set(x for x,y in points));ys=sorted(set(y for x,y in points))
    if len(xs)<2 or len(ys)<2:return None
    w,h=xs[-1]-xs[0],ys[-1]-ys[0]
    if min(w,h)<=0:return None
    edges=list(zip(points,points[1:]+points[:1]))
    if any(x!=u and y!=v for (x,y),(u,v) in edges):return None
    if len(points)==4 and len(xs)==len(ys)==2 and 2.2<=w/h<=5:
        return '-',(xs[0],ys[0],w,h)
    if len(points)!=12 or len(xs)!=4 or len(ys)!=4 or not .75<=w/h<=1.33:return None
    expected={(xs[i],ys[j]) for i,j in [(0,1),(1,1),(1,0),(2,0),(2,1),(3,1),
              (3,2),(2,2),(2,3),(1,3),(1,2),(0,2)]}
    if set(points)!=expected:return None
    if not (.15<(xs[2]-xs[1])/w<.5 and .15<(ys[2]-ys[1])/h<.5):return None
    area=abs(sum(x*v-u*y for (x,y),(u,v) in edges))/2
    target=w*(ys[2]-ys[1])+h*(xs[2]-xs[1])-(xs[2]-xs[1])*(ys[2]-ys[1])
    if abs(area-target)>max(.1,target*.001):return None
    return '+',(xs[0],ys[0],w,h)


def probe(page):
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    if int(page.get('/Rotate', 0)) % 360:
        return None
    fragments, rectangles = [], set()
    unsupported = False

    def position(x, y, matrix):
        a,b,c,d,e,f = map(float,matrix)
        return a*x+c*y+e, b*x+d*y+f

    paths, symbols = [], []
    path_invalid = False
    def operand(op, args, cm, tm):
        nonlocal path_invalid
        a,b,c,d,_,_ = map(float,cm)
        axis_aligned = abs(b)<1e-6 and abs(c)<1e-6 and a>0 and d>0
        if op in (b'm',b'l',b're'):
            if not axis_aligned:path_invalid=True;return
            if op==b're':
                x,y,w,h=map(float,args)
                points=[position(u,v,cm) for u,v in [(x,y),(x+w,y),(x+w,y+h),(x,y+h)]]
                paths.append(points)
            elif op==b'm':paths.append([position(float(args[0]),float(args[1]),cm)])
            elif paths:paths[-1].append(position(float(args[0]),float(args[1]),cm))
        elif op in (b'c',b'v',b'y',b'W',b'W*'):
            path_invalid=True
        elif op in (b'f',b'f*',b'B',b'B*',b'b',b'b*',b'S',b's',b'n'):
            if not path_invalid and len(paths)==1:
                points=[tuple(round(v,2) for v in point) for point in paths[0]]
                if op in (b'S',b's',b'B',b'B*',b'b',b'b*') and len(points)==4:
                    xs=sorted(set(x for x,y in points));ys=sorted(set(y for x,y in points))
                    if len(xs)==len(ys)==2:
                        x,y=xs[0],ys[0];w,h=xs[-1]-x,ys[-1]-y
                        if .25*width<w<.49*width and .12*height<h<.4*height:
                            rectangles.add((x,y,w,h))
                if op in (b'f',b'f*',b'B',b'B*',b'b',b'b*'):
                    symbol=polygon_symbol(points)
                    if symbol:symbols.append(symbol)
            paths.clear();path_invalid=False

    def text(value,cm,tm,font,size):
        nonlocal unsupported
        if not value.strip(): return
        if abs(float(tm[1]))>1e-6 or abs(float(tm[2]))>1e-6 or abs(float(cm[1]))>1e-6 or abs(float(cm[2]))>1e-6:
            unsupported=True;return
        x,y=position(float(tm[4]),float(tm[5]),cm)
        fragments.append(dict(text=value.strip(),x=x,y=y))

    page.extract_text(visitor_text=text,visitor_operand_before=operand)
    if unsupported or len(rectangles)!=4: return None
    rects=sorted(rectangles,key=lambda r:(r[0],-r[1]))
    left,right=rects[:2],rects[2:]
    if abs(left[0][0]-left[1][0])>2 or abs(right[0][0]-right[1][0])>2: return None
    if left[0][0]+left[0][2]>=right[0][0]:return None
    if any(abs(a[1]-b[1])>2 or abs(a[3]-b[3])>2 for a,b in zip(left,right)):return None

    def lines(items):
        rows=[]
        for item in sorted(items,key=lambda f:(-f['y'],f['x'])):
            row=next((r for r in rows if abs(r[0]['y']-item['y'])<2),None)
            if row is None:rows.append([item])
            else:row.append(item)
        return [' '.join(f['text'] for f in sorted(row,key=lambda f:f['x'])) for row in rows]

    groups=[]
    assigned=set()
    for column in (left,right):
        x,y,w,h=column[0]
        headers=[f for f in fragments if x<=f['x']<x+w and y+h < f['y'] < y+h+.07*height]
        if not headers:return None
        heading=' '.join(lines(headers)).replace(' - ','-')
        for index,(x,y,w,h) in enumerate(column):
            members=[f for f in fragments if x<=f['x']<x+w and y<=f['y']<y+h]
            if not members:return None
            assigned.update(id(f) for f in members+headers)
            groups.append(dict(heading=heading,position='upper' if index==0 else 'lower',
                               bounds=[x,y,w,h],lines=lines(members)))
    detected=[]
    for group in groups:
        x,y,w,h=group['bounds']
        candidates=[]
        for sign,(sx,sy,sw,sh) in symbols:
            if (x<sx and y<sy and sx+sw<x+w and sy+sh<y+h
                and .12<sw/w<.4 and abs((sx+sw/2)-(x+w/2))<.2*w
                and abs((sy+sh/2)-(y+h/2))<.25*h):
                candidates.append(sign)
        detected.append(candidates[0] if len(candidates)==1 else None)
    resolved=(all(detected) and detected[0]!=detected[1] and detected[2]!=detected[3]
              and detected[0]==detected[2] and detected[1]==detected[3])
    for group,sign in zip(groups,detected):
        group['symbol']=sign if resolved else None
    return dict(groups=groups,other_text=lines([f for f in fragments if id(f) not in assigned]),
                polarity='resolved_symbols' if resolved else 'unresolved: do not infer polarity from position')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('pdf');parser.add_argument('--output',required=True)
    args=parser.parse_args();reader=PdfReader(args.pdf)
    report=[dict(page=i+1,result=probe(page)) for i,page in enumerate(reader.pages)]
    Path(args.output).write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({'pages':len(report),'matched_pages':[r['page'] for r in report if r['result']]}))
