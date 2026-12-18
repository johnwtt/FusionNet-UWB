#!/usr/bin/env python3
"""Write slides.pdfpc (speaker notes for pdfpc) from the \\note{...} blocks in slides.tex.
One frame = one PDF page (the deck has no overlays); the script checks this against slides.pdf.
Usage: python3 make_pdfpc.py   then   pdfpc slides.pdf"""
import json, os, re, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'slides.tex'), encoding='utf-8').read()
body = src[src.index('\\begin{document}'):]

def braced(s, i):            # s[i] is just after '{': return the text up to the matching '}'
    j, d = i, 1
    while d:
        c = s[j]
        if c == '\\': j += 2; continue
        d += (c == '{') - (c == '}'); j += 1
    return s[i:j - 1]

notes = []
for m in re.finditer(r'\\begin\{frame\}', body):
    frame = body[m.end():body.index('\\end{frame}', m.end())]
    n = re.search(r'\\note\{', frame)
    text = braced(frame, n.end()) if n else ''
    text = re.sub(r'\\([%&#_$])', r'\1', text)
    # markdown view (wraps lines); one paragraph per source line, markdown special characters escaped
    lines = [re.sub(r'([*_#`\[\]<>])', r'\\\1', ' '.join(l.split())) for l in text.splitlines() if l.strip()]
    notes.append('\n\n'.join(lines))

pages = int(re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', os.path.join(HERE, 'slides.pdf')], capture_output=True, text=True).stdout).group(1))
if pages != len(notes):
    raise SystemExit(f'slides.pdf has {pages} pages but slides.tex has {len(notes)} frames: rebuild the PDF first')
out = dict(pdfpcFormat=2, disableMarkdown=False,
           pages=[dict(idx=i, label=str(i + 1), overlay=0, forcedOverlay=False, hidden=False, note=t) for i, t in enumerate(notes)])
json.dump(out, open(os.path.join(HERE, 'slides.pdfpc'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(f'slides.pdfpc: {sum(map(bool, notes))}/{len(notes)} slides have notes')
