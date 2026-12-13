"""Makes the report PDF from report.md (needs Google Chrome). Run: python report/make_pdf.py"""
import re,html,base64,subprocess,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent; SRC=H
L=(SRC/'report.md').read_text(encoding='utf-8').split('\n')
def inl(s):
    s=html.escape(s,quote=False)
    s=re.sub(r'`([^`]+)`',r'<code>\1</code>',s); s=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',s)
    return re.sub(r'\*(.+?)\*',r'<i>\1</i>',s)
out=[];i=0
while i<len(L):
    l=L[i].rstrip()
    if not l: i+=1; continue
    m=re.match(r'(#+) (.*)',l)
    if m: out.append(f'<h{len(m[1])}>{inl(m[2])}</h{len(m[1])}>')
    elif l.startswith('!['):
        p=re.search(r'\((.*?)\)',l)[1]; out.append('<img src="data:image/png;base64,'+base64.b64encode((SRC/p).read_bytes()).decode()+'">')
    elif l.startswith('|'):
        R=[]
        while i<len(L) and L[i].startswith('|'): R.append([c.strip() for c in L[i].strip().strip('|').split('|')]); i+=1
        out.append(('<table class="s">' if len(R)<12 else '<table>')+'<thead><tr>'+''.join(f'<th>{inl(c)}</th>' for c in R[0])+'</tr></thead>'+''.join('<tr>'+''.join(f'<td>{inl(c)}</td>' for c in r)+'</tr>' for r in R[2:])+'</table>'); continue
    elif re.match(r'(- |\d+\. )',l):
        o=l[0]!='-'; pat=r'\d+\. ' if o else r'- '; I=[]
        while i<len(L) and re.match(pat,L[i]): I.append(re.sub('^'+pat,'',L[i].rstrip())); i+=1
        t='ol' if o else 'ul'; out.append(f'<{t}>'+''.join(f'<li>{inl(x)}</li>' for x in I)+f'</{t}>'); continue
    elif re.match(r'^\*[^*].*\*$',l): out.append(f'<p class="cap">{inl(l)}</p>')
    elif re.match(r'Table A?\d+\. ',l): out.append('<p class="tc"><b>'+inl(l.split('. ',1)[0])+'.</b> '+inl(l.split('. ',1)[1])+'</p>')
    else: out.append(f'<p>{inl(l)}</p>')
    i+=1
css='''@page{size:A4;margin:20mm 18mm}body{font:10.5pt/1.45 Cambria,serif;color:#1b1b1b}h1,h2,h3{font-family:Arial,sans-serif;line-height:1.25;break-after:avoid}
h1{font-size:20pt}h2{font-size:14pt;margin:22pt 0 6pt}h3{font-size:11.5pt;margin:14pt 0 4pt}img{display:block;max-width:100%;max-height:200mm;margin:10pt auto 4pt;break-after:avoid}
table{border-collapse:collapse;width:100%;font:8.5pt/1.35 Arial,sans-serif;margin:8pt 0 10pt}th,td{border-bottom:.5pt solid #bbb;padding:3.5pt 5pt;text-align:left;vertical-align:top}th{border-bottom:1pt solid #333}thead{display:table-header-group}tr,table.s{break-inside:avoid}
.cap{font-size:9pt;color:#444}code{font:8.5pt Consolas,monospace;overflow-wrap:anywhere}p{orphans:3;widows:3}.tc{font:9pt/1.3 Arial,sans-serif;margin:12pt 0 2pt;break-after:avoid}li{margin:3pt 0}'''
t=Path(tempfile.mkdtemp())/'r.html'
t.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Is Calibration-Aware Feature Selection Needed?</title><style>{css}</style>'+'\n'.join(out),encoding='utf-8')
pdf=H/'NeuroBoruta_FracAtlas_report.pdf'
subprocess.run([r'C:\Program Files\Google\Chrome\Application\chrome.exe','--headless','--disable-gpu','--no-pdf-header-footer',f'--user-data-dir={t.parent/"c"}',f'--print-to-pdf={pdf}',t.as_uri()],check=True,capture_output=True)
print(pdf,pdf.stat().st_size)
