#!/usr/bin/env python3
"""Talks to ONE running llama-server on 127.0.0.1 (started by 4-test.sh) and runs one measurement pass.
Only the Python standard library; no network beyond 127.0.0.1.

    drive.py PORT OUTDIR DEPTH LABEL MODE ACTION DOCLIST
ACTION:
  read      tokenize the document to DEPTH tokens, read it once (reading speed), save the server's state to a file
  restore   load that saved state instead of reading (so both builds answer from the exact same state)
After either action it asks 3 requests (400 tokens, temperature 0) from the saved state and measures reading
6144 more tokens at that depth. Writes OUTDIR/LABEL-MODE.json.
"""
import json, os, sys, time, urllib.request

port, out, depth, label, mode, action, doclist = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]
base = 'http://127.0.0.1:%s' % port
state = 'doc-%s.bin' % mode


def post(path, body, timeout=14400):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def tok(s, special):
    return post('/tokenize', {'content': s, 'add_special': special, 'parse_special': True})['tokens']


CODE = ("def parse_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n            line = line.strip()\n"
        "            if not line or line.startswith('#'):\n                continue\n            key, _, value = line.partition('=')\n"
        "            cfg[key.strip()] = value.strip()\n    return cfg\n")
PROMPTS = [
    ('write-code', "Write a Python class LRUCache with get and put methods, O(1) each, with type hints and a short docstring per method. Then write five pytest tests for it. Reply with code only."),
    ('edit-code', "Here is a function:\n\n" + CODE + "\nRewrite it so that values in double quotes keep their inner spaces, lines without '=' raise ValueError with the line number, and keys are lower-cased. Return the full updated function, then the same function again with logging added."),
    ('prose', "Explain in about 300 words how a hash table handles collisions, comparing chaining and open addressing."),
]

# the document: llama.cpp's own source and docs (a fixed, sorted list of files, the same on every Mac), read in
# that order and repeated if needed, tokenized about 200 KB at a time until there are enough tokens
files = [p for p in open(doclist).read().split('\n') if p]
tpl = post('/apply-template', {'messages': [{'role': 'user', 'content': '@@DOC@@@@REQ@@'}]})['prompt']
head, rest = tpl.split('@@DOC@@')
tail = rest.split('@@REQ@@')[1]
doc, buf, i = [], '', 0
while len(doc) < depth + 6144:
    buf += open(files[i % len(files)], encoding='utf-8', errors='replace').read() + '\n'
    i += 1
    if len(buf) >= 200000:
        doc += tok(buf, False); buf = ''
P = tok(head, True) + doc[:depth]

res = {'label': label, 'mode': mode, 'depth': depth, 'requests': {}}
if action == 'read':
    t0 = time.time()
    r = post('/completion', {'prompt': P, 'n_predict': 1, 'temperature': 0, 'seed': 1, 'cache_prompt': True})
    res['doc_read_tps'] = r.get('timings', {}).get('prompt_per_second')
    print('  %-9s %-5s read the %d-token document in %.0f s: %.1f tokens/s' % (label, mode, len(P), time.time() - t0, res['doc_read_tps'] or 0), flush=True)
    post('/slots/0?action=save', {'filename': state})
else:
    print('  %-9s %-5s uses the saved document state (not read again)' % (label, mode), flush=True)

# warm-up (not timed): the first requests after a server starts also compile its GPU kernels, which would make
# whichever build runs first look slower; one short throwaway reply per mode avoids that
post('/slots/0?action=restore', {'filename': state})
post('/completion', {'prompt': P + tok("\n\nSay hello." + tail, False), 'n_predict': 48, 'temperature': 0, 'seed': 1, 'cache_prompt': True})

for name, p in PROMPTS:
    post('/slots/0?action=restore', {'filename': state})
    S = tok("\n\n---\nThe text above is background only. Now do this task:\n\n" + p + tail, False)
    r = post('/completion', {'prompt': P + S, 'n_predict': 400, 'temperature': 0, 'seed': 1, 'cache_prompt': True})
    t = r.get('timings', {})
    res['requests'][name] = {'content': r.get('content', ''), 'tps': t.get('predicted_per_second'),
                             'n': t.get('predicted_n'), 'reread': t.get('prompt_n'),
                             'drafted': t.get('draft_n'), 'accepted': t.get('draft_n_accepted')}
    print('  %-9s %-5s %-10s %7.2f tokens/s  (%d tokens)' % (label, mode, name, t.get('predicted_per_second') or 0, t.get('predicted_n') or 0), flush=True)

if mode == 'plain':
    post('/slots/0?action=restore', {'filename': state})
    r = post('/completion', {'prompt': P + doc[depth:depth + 6144], 'n_predict': 1, 'temperature': 0, 'seed': 1, 'cache_prompt': True})
    res['read6k_tps'] = r.get('timings', {}).get('prompt_per_second')
    print('  %-9s %-5s reading 6144 more tokens at this depth: %.1f tokens/s' % (label, mode, res['read6k_tps'] or 0), flush=True)

json.dump(res, open(os.path.join(out, '%s-%s.json' % (label, mode)), 'w'), indent=1)
