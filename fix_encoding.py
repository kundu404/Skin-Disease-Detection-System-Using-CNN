"""Fix mojibake (double-encoded UTF-8) in HTML templates."""
import os

TMPL = os.path.join(os.path.dirname(__file__), 'templates')

# These are the garbled sequences that appear in the files
# They result from UTF-8 bytes being mis-interpreted as Latin-1 then re-encoded as UTF-8
FIXES = [
    ('â€"',  '&mdash;'),   # em dash U+2014
    ('â€"',  '&ndash;'),   # en dash U+2013 (fallback)
    ('â€˜',  '&lsquo;'),   # left single quote
    ('â€™',  '&rsquo;'),   # right single quote
    ('â€œ',  '&ldquo;'),   # left double quote
    ('â€\x9d', '&rdquo;'), # right double quote
    ('â€¦',  '&hellip;'),  # ellipsis
]

for fn in sorted(os.listdir(TMPL)):
    if not fn.endswith('.html'):
        continue
    path = os.path.join(TMPL, fn)
    with open(path, encoding='utf-8') as f:
        txt = f.read()
    orig = txt
    for bad, good in FIXES:
        txt = txt.replace(bad, good)
    if txt != orig:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(txt)
        print(f'Fixed: {fn}')
    else:
        print(f'Clean: {fn}')
