#!/bin/zsh
# Long accuracy check: does our build give exactly the same output as unmodified llama.cpp, and is that output sane?
#   zsh studio/long_validate.sh MODEL.gguf MTP_HEAD.gguf [PARTS]   PARTS default "gen answers needle kld seed chat"
#   zsh studio/long_validate.sh MODEL.gguf - [PARTS]                no MTP head (same as NO_HEAD=1)
#   NO_HEAD=1 zsh studio/long_validate.sh MODEL.gguf [...]           no MTP head: every head-mode run is skipped
#     (gen is run and compared in plain mode only) and needle is left out unless NEEDLE=1; PARTS default then
#     "gen answers kld seed chat". SUMMARY.txt says "head: not run" and expects no head outputs.
#   NEEDLE=0 leaves needle out in any mode; NEEDLE=1 keeps it (if it is in PARTS) also when there is no head.
# Builds: BUILDS="srv-baseline srv-all20" (default); the first one is the reference (upstream).
#   A BUILDS entry NAME+TAG runs build NAME with the environment in $ENV_TAG (as in studio/spec_depth.sh).
# Parts:
#   gen     10 varied prompts (code, debugging, math with a known answer, logic, prose, summary, translation, JSON,
#           list, explanation), 2000 tokens each, temperature 0, thinking as the template defaults (on for Qwen);
#           every build plain and with the MTP head. This pass is for identity.
#   answers the same 10 prompts with thinking turned off (plain server), so the answers are written within the token
#           limit; identity is compared, and answer checks run: math 2870, logic names the 'Mixed' box, list has
#           40 numbered lines, translation has French/Spanish/German sections, JSON parses.
#   needle  a DEPTH-token document (default 262144-512) with 5 made-up facts at 10/30/50/70/90%; read once per build,
#           then 5 questions from the saved state. The 1-token reply right after reading is saved with its top-20
#           probabilities and compared exactly (very sensitive check of the reading path).
#   kld     llama-perplexity KL divergence of each build against the reference on wikitext. The base file stores
#           log-probs rounded to 16 bits, so even the reference against itself is not exactly 0: the reference is run
#           against its own base file as a control, and every build's whole statistics block must be text-identical
#           to the control's.
#   seed    3 prompts sampled at temperature 0.8, top_p 0.95, seed 42: same text in every build?
#   chat    an 8-turn conversation with the prompt cache on: same text per turn in every build?
# Identity = same text, same tokens_predicted and same stop_type as the reference. An empty reply counts as
# PASS-EMPTY (incomplete). "OVERALL: ALL IDENTICAL" only when every expected comparison ran and passed;
# otherwise "OVERALL: INCOMPLETE (n missing)" or "OVERALL: DIFFERENCES (n)".
# Sanity flags (reported, never fail the run): repeated-text loops, bad characters, empty output, wrong answers,
# needle number missing, thinking block not finished within the token limit (THINK_UNFINISHED).
#   QUICK=1          small sizes for a dry run      DEPTH=N  needle document size     DRAFT=3  tokens drafted ahead
#   KLD_CTX / KLD_CHUNKS   override -c / --chunks   KEEP_KLD=1 keep the (large) KLD base file
#   OUT_DIR=path     write the results there instead of results/validate-<date> (must be new or empty)
#   THINK=off        ask the chat template to turn thinking off for gen/seed/chat too (needle/answers always off)
#   PORT=18797       server port; the run refuses to start if something already listens there
#   On a machine with less than 16 GB of memory (the mini) the run refuses to start without QUICK=1
#   (ALLOW_FULL_SMALL=1 overrides).
# Studio notes: run stop other programs that use the model first (a 20 GB model, a 266k-context needle server, the slot file and a
# loaded Ollama model together can run out of memory); restart them afterwards. tools/with_lock.sh is a
# mini-only tool, not needed on the Studio.
# Output: results/validate-<date>/ (texts/, per-part logs, SUMMARY.txt).
ROOT=${0:A:h:h}; cd $ROOT
M=${1:A}; HEAD_ARG=$2
NO_HEAD=${NO_HEAD:-0}; [[ $NO_HEAD == 1 ]] || NO_HEAD=0; [[ $HEAD_ARG == - ]] && NO_HEAD=1
NEEDLE=${NEEDLE:-}
NOTES=()
if (( NO_HEAD )); then
  HEAD=""
  [[ -n $HEAD_ARG && $HEAD_ARG != - ]] && NOTES+="NO_HEAD=1: the head argument $HEAD_ARG is ignored"
  [[ $NEEDLE == 1 ]] && DEFPARTS="gen answers needle kld seed chat" || DEFPARTS="gen answers kld seed chat"
else
  HEAD=${HEAD_ARG:+${HEAD_ARG:a}}; DEFPARTS="gen answers needle kld seed chat"
fi
PARTS=(${=${3:-$DEFPARTS}})
usage() { print "usage: zsh studio/long_validate.sh MODEL.gguf MTP_HEAD.gguf [\"gen answers needle kld seed chat\"]"
          print "       zsh studio/long_validate.sh MODEL.gguf - [\"gen answers kld seed chat\"]   (no MTP head; or NO_HEAD=1)"; exit 2; }
[[ -f $M ]] || usage
(( NO_HEAD )) || [[ -n $HEAD && -f $HEAD ]] || usage
QUICK=${QUICK:-0}; DRAFT=${DRAFT:-3}; PORT=${PORT:-18797}
# a full run needs far more memory and time than the 8 GB mini has
mem=$(sysctl -n hw.memsize 2>/dev/null); mem=${mem:-0}
if (( ! QUICK && mem > 0 && mem < 16 * 1024 * 1024 * 1024 )) && [[ $ALLOW_FULL_SMALL != 1 ]]; then
  print "this machine has $(( mem / 1024 / 1024 / 1024 )) GB of memory: run with QUICK=1 (or ALLOW_FULL_SMALL=1 if you really mean it)"; exit 2
fi
if (( QUICK )); then DEPTH=${DEPTH:-3000}; KLD_CTX=${KLD_CTX:-512}; KLD_CHUNKS=${KLD_CHUNKS:-2}
else DEPTH=${DEPTH:-$((262144 - 512))}; KLD_CTX=${KLD_CTX:-4096}; KLD_CHUNKS=${KLD_CHUNKS:-20}; fi
SMALL_CTX=${SMALL_CTX:-16384}
DOC=wikitext-2-raw/wiki.test.raw
[[ -f $DOC ]] || { print "missing $DOC"; exit 2; }
BUILDS=(${=BUILDS:-srv-baseline srv-all20}); REF=$BUILDS[1]
for p in $PARTS; do [[ " gen answers needle kld seed chat " == *" $p "* ]] || { print "unknown part: $p (use gen answers needle kld seed chat)"; exit 2; }; done
# needle: left out without a head (unless NEEDLE=1), or always with NEEDLE=0
if (( ${PARTS[(Ie)needle]} )); then
  if [[ $NEEDLE == 0 ]]; then PARTS=(${PARTS:#needle}); NOTES+="NEEDLE=0: needle not run"
  elif (( NO_HEAD )) && [[ $NEEDLE != 1 ]]; then PARTS=(${PARTS:#needle}); NOTES+="NO_HEAD=1: needle not run (NEEDLE=1 to run it)"; fi
fi
(( $#PARTS )) || { print "no parts left to run"; exit 2; }
UB=(${(u)BUILDS}); (( ${#UB} >= 2 && ${#UB} == ${#BUILDS} )) || { print "BUILDS needs at least 2 different builds, each once: $BUILDS"; exit 2; }
port_busy() { lsof -nP -iTCP:$PORT -sTCP:LISTEN > /dev/null 2>&1; }
port_busy && { print "port $PORT is already in use (another server?); stop it or set PORT=..."; lsof -nP -iTCP:$PORT -sTCP:LISTEN; exit 2; }
OUT=${OUT_DIR:-results/validate-$(date +%Y%m%d-%H%M%S)}
# never mix in texts/logs of an earlier run
[[ -d $OUT && -n $(ls -A $OUT 2>/dev/null) ]] && { print "OUT_DIR $OUT is not empty; use a new folder"; exit 2; }
mkdir -p $OUT/slots $OUT/texts $OUT/logs; OUT=${OUT:A}
SPEC=(); (( NO_HEAD )) || SPEC=(--spec-type draft-mtp -md $HEAD --spec-draft-n-max $DRAFT)
caffeinate -i -w $$ &

SPID=""
cleanup() { [[ -n $SPID ]] && { kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; }; SPID=""; rm -f $OUT/slots/*.bin(N); [[ -z $KEEP_KLD ]] && rm -f $OUT/kld/*.kld(N); }
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

log() { print -- "$*" | tee -a $OUT/RUN.txt; }
has() { (( ${PARTS[(Ie)$1]} )); }

# ---------------------------------------------------------------- python driver
cat > $OUT/drive.py <<'PY'
import json, sys, time, os, re, math, glob, hashlib, itertools, unicodedata, urllib.request

def post(port, path, body, timeout=14400):
    req = urllib.request.Request('http://127.0.0.1:%s%s' % (port, path), data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

CODE_BUG = '''def merge_sorted(a, b, out=[]):
    """Merge two sorted lists into one sorted list."""
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    out.extend(a[i:])
    return out

def find_first(xs, target):
    """Return the index of the first occurrence of target in sorted xs, or -1."""
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < target:
            lo = mid
        else:
            hi = mid
    return lo if xs[lo] == target else -1
'''
PASSAGE = ("The town of Harrow Creek built its first public water system in 1887, after a dry summer left most private wells "
  "empty. The council borrowed money to dam a small stream two miles north of the town and laid wooden pipes along the main "
  "road. The wooden pipes leaked badly, and within ten years the town replaced most of them with cast iron. In 1912 a typhoid "
  "outbreak sickened forty residents; an engineer hired by the council traced it to a cattle farm upstream of the dam. The "
  "town bought the farm, planted trees along the stream banks, and added a sand filter at the reservoir. Cases of typhoid "
  "dropped to zero within two years. By 1950 the town had grown to eight thousand people and the reservoir could no longer "
  "keep up in summer, so a second intake was built on the larger Mill River, with chlorination from the start. The old dam "
  "was kept as a backup until 1978, when a flood damaged its spillway; rather than repair it, the town removed the dam and "
  "restored the stream, which now hosts a small trout population and a walking trail that is popular with families.")
GEN = [
  ('code-write', "Write a Python class LRUCache with get and put methods, O(1) each, using a dict and a doubly linked list (do not use OrderedDict). Add type hints and a docstring per method. Then write eight pytest tests covering eviction order, updates of existing keys, capacity 1, and missing keys."),
  ('code-debug', "The following Python code has bugs. Find every bug, explain each one in a sentence, and give the corrected code.\n\n" + CODE_BUG),
  ('math', "Solve step by step. A shop sells pencils at 3 for $0.75 and notebooks at $2.40 each. Maya buys 18 pencils and 7 notebooks and pays with a $50 bill. How much change does she get, in cents? Show your working, then end with a line of the form 'ANSWER: <number of cents>'."),
  ('logic', "Three boxes are labelled 'Apples', 'Oranges' and 'Mixed'. Every label is wrong. You may take one fruit from one box without looking inside. Which box should you pick from, and how do you then label all three boxes correctly? Explain the reasoning fully, then state the final labelling."),
  ('prose', "Write a short story of about 1200 words about a lighthouse keeper on a remote island who receives a letter that was posted forty years ago. Give it a clear beginning, middle and end, with dialogue."),
  ('summarise', "Summarise the following passage in exactly three bullet points, then give a one-sentence title for it.\n\n" + PASSAGE),
  ('translate', "Translate the following paragraph into French, then into Spanish, then into German. Label each translation.\n\n\"The library opens at nine in the morning, but the reading room on the second floor stays closed until noon on weekdays. Visitors who want to use the old maps must ask at the front desk and leave an identity card. Photographs are allowed without flash.\""),
  ('json', "Return a JSON array of 6 made-up books. Each element must be an object with the keys \"title\" (string), \"author\" (string), \"year\" (integer between 1900 and 2020), \"genres\" (array of 1 to 3 strings) and \"in_print\" (boolean). Output only the JSON, with no other text and no code fences."),
  ('list', "List 40 distinct ideas for weekend activities a family with two young children could do on a rainy day at home. Number them 1 to 40, one short line each."),
  ('explain', "Explain to a beginner how TCP congestion control works: slow start, congestion avoidance, fast retransmit and fast recovery. Use a worked example with numbers for the congestion window, and finish with a short summary table."),
]
MATH_ANSWER = '2870'
SEED = [
  ('story-open', "Write the opening two paragraphs of a mystery novel set in a mountain village during a snowstorm."),
  ('poem', "Write a poem of 16 lines about the first frost of autumn, with a rhyme scheme of your choice."),
  ('names', "Suggest 25 names for a small neighbourhood coffee shop that also sells second-hand books, with one sentence on each."),
]
CHAT = [
  "I want to start a small vegetable garden in my backyard. It gets about 6 hours of sun. What should I plant first?",
  "Good ideas. How should I prepare the soil? It's mostly clay.",
  "How far apart should I plant the tomatoes and the lettuce you mentioned?",
  "What's a simple watering schedule for those plants in a hot summer?",
  "Some leaves on my tomatoes are turning yellow from the bottom up. What could be happening?",
  "Can you make me a week-by-week checklist for the first month?",
  "Now summarise everything we discussed in a short list I can print.",
  "Finally, which three mistakes do beginners make most often with gardens like mine?",
]
NEEDLES = [
  (0.10, "The secret code for the blue door is 7391.", "What is the secret code for the blue door?", "7391"),
  (0.30, "The red box in the attic holds exactly 4826 marbles.", "How many marbles does the red box in the attic hold?", "4826"),
  (0.50, "Captain Orlov's locker combination is 1597.", "What is Captain Orlov's locker combination?", "1597"),
  (0.70, "The green safe at the harbour office opens with the number 8264.", "What number opens the green safe at the harbour office?", "8264"),
  (0.90, "The library vault was sealed in the year 3058 according to the plaque.", "In what year was the library vault sealed according to the plaque?", "3058"),
]

def template(port, messages, think):
    body = {'messages': messages}
    if think == 'off':
        body['chat_template_kwargs'] = {'enable_thinking': False}
    return post(port, '/apply-template', body)['prompt']

def opened(prompt):
    """True if the chat template already opened a thinking block (the reply then starts inside it)."""
    return prompt.rstrip().endswith('<think>')

def save(out, part, build, mode, name, r, extra=None):
    d = '%s/texts/%s' % (out, part); os.makedirs(d, exist_ok=True)
    base = '%s/%s__%s__%s' % (d, build, mode, name)
    with open(base + '.txt', 'w', encoding='utf-8', errors='surrogatepass') as f:
        f.write(r.get('content', ''))
    meta = {k: r.get(k) for k in ('stop_type', 'stopped_eos', 'stopped_limit', 'stopped_word', 'tokens_predicted', 'tokens_evaluated', 'timings')}
    meta.update(extra or {})
    json.dump(meta, open(base + '.json', 'w'), indent=1)

def tps(r):
    t = r.get('timings', {})
    s = '%7.2f tok/s %5d tok' % (t.get('predicted_per_second', float('nan')), t.get('predicted_n', 0))
    if 'draft_n' in t: s += '  drafted %s accepted %s' % (t.get('draft_n'), t.get('draft_n_accepted'))
    return s

def run(out, port, build, mode, tasks, quick, doc, depth, think):
    quick = quick == '1'
    for task in tasks.split(','):
        if task in ('gen', 'answers'):
            # gen: thinking as configured (identity); answers: thinking off, so the answer checks see real answers
            n = (150 if task == 'gen' else 400) if quick else 2000
            th = think if task == 'gen' else 'off'
            for name, p in GEN:
                try:
                    prompt = template(port, [{'role': 'user', 'content': p}], th)
                    r = post(port, '/completion', {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'seed': 1, 'cache_prompt': False})
                    save(out, task, build, mode, name, r, {'think_open': opened(prompt)})
                    print('%-6s %-14s %-5s %-11s %s  stop %s' % (task, build, mode, name, tps(r), r.get('stop_type')), flush=True)
                except Exception as e:
                    print('%-6s %-14s %-5s %-11s FAILED (%s)' % (task, build, mode, name, e), flush=True)
        elif task == 'seed':
            n = 80 if quick else 400
            for name, p in SEED:
                try:
                    prompt = template(port, [{'role': 'user', 'content': p}], think)
                    r = post(port, '/completion', {'prompt': prompt, 'n_predict': n, 'temperature': 0.8, 'top_p': 0.95, 'seed': 42, 'cache_prompt': False})
                    save(out, 'seed', build, mode, name, r, {'think_open': opened(prompt)})
                    print('seed   %-14s %-5s %-11s %s' % (build, mode, name, tps(r)), flush=True)
                except Exception as e:
                    print('seed   %-14s %-5s %-11s FAILED (%s)' % (build, mode, name, e), flush=True)
        elif task == 'chat':
            n = 60 if quick else 300
            msgs = []
            for i, u in enumerate(CHAT, 1):
                name = 'turn%d' % i
                try:
                    msgs.append({'role': 'user', 'content': u})
                    prompt = template(port, msgs, think)
                    r = post(port, '/completion', {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'seed': 1, 'cache_prompt': True})
                    t = r.get('timings', {})
                    save(out, 'chat', build, mode, name, r, {'reread': t.get('prompt_n'), 'prompt_tokens': r.get('tokens_evaluated'), 'think_open': opened(prompt)})
                    print('chat   %-14s %-5s %-11s %s  re-read %5s of %5s prompt tokens' % (build, mode, name, tps(r), t.get('prompt_n'), r.get('tokens_evaluated')), flush=True)
                    msgs.append({'role': 'assistant', 'content': r.get('content', '')})
                except Exception as e:
                    print('chat   %-14s %-5s %-11s FAILED (%s)' % (build, mode, name, e), flush=True)
                    break
        elif task == 'needle':
            depth = int(depth)
            tpl = template(port, [{'role': 'user', 'content': '@@DOC@@@@REQ@@'}], 'off')
            head, rest = tpl.split('@@DOC@@'); tail = rest.split('@@REQ@@')[1]
            tok = lambda s, sp: post(port, '/tokenize', {'content': s, 'add_special': sp, 'parse_special': True})['tokens']
            text = open(doc, encoding='utf-8', errors='replace').read()
            if quick: text = text[:200000]
            doc_toks = []
            while len(doc_toks) < depth:
                doc_toks += tok(text, False)
            doc_toks = doc_toks[:depth]
            for frac, fact, _, _ in sorted(NEEDLES, reverse=True):
                pos = int(frac * depth)
                doc_toks[pos:pos] = tok('\n' + fact + '\n', False)
            doc_toks = doc_toks[:depth]
            P = tok(head, True) + doc_toks
            fname = 'needle-%s.bin' % build
            t0 = time.time()
            try:
                # n_probs > 0 here only (it turns off the greedy-scan fast path, which matters for generation, not reading)
                r = post(port, '/completion', {'prompt': P, 'n_predict': 1, 'temperature': 0, 'seed': 1, 'cache_prompt': True, 'n_probs': 20})
            except Exception as e:
                print('needle %-14s %-5s read FAILED (%s)' % (build, mode, e), flush=True); continue
            save(out, 'needle', build, mode, 'q0-read', r, {'probs': r.get('completion_probabilities')})
            t = r.get('timings', {})
            print('needle %-14s %-5s read %d tokens in %.0f s: %.1f tokens/s' % (build, mode, t.get('prompt_n', 0), time.time() - t0, t.get('prompt_per_second', float('nan'))), flush=True)
            json.dump({'read_tokens': t.get('prompt_n'), 'read_tps': t.get('prompt_per_second'), 'wall_s': time.time() - t0},
                      open('%s/texts/needle-read-%s.json' % (out, build), 'w'))
            saved = True
            try: post(port, '/slots/0?action=save', {'filename': fname})
            except Exception as e:
                saved = False; print('  (could not save the state: %s; each question re-reads the document)' % e, flush=True)
            for i, (frac, fact, q, ans) in enumerate(NEEDLES, 1):
                name = 'q%d-%d%%' % (i, round(frac * 100))
                try:
                    if saved: post(port, '/slots/0?action=restore', {'filename': fname})
                    S = tok("\n\n---\nAnswer from the document above only. " + q + " Reply with just the number." + tail, False)
                    r = post(port, '/completion', {'prompt': P + S, 'n_predict': 40, 'temperature': 0, 'seed': 1, 'cache_prompt': True})
                    found = ans in r.get('content', '')
                    save(out, 'needle', build, mode, name, r, {'expected': ans, 'found': found, 'reread': r.get('timings', {}).get('prompt_n')})
                    print('needle %-14s %-5s %-11s expected %s: %-5s re-read %s  answer: %r' % (build, mode, name, ans, 'FOUND' if found else 'MISSING', r.get('timings', {}).get('prompt_n'), r.get('content', '')[:80]), flush=True)
                except Exception as e:
                    print('needle %-14s %-5s %-11s FAILED (%s)' % (build, mode, name, e), flush=True)

# ---------------------------------------------------------------- sanity
def loop_score(s, minlen=40, pmax=500):
    """Most consecutive copies of any block of >= minlen chars (period <= pmax). Returns (copies, block_len)."""
    best = (1, 0)
    n = len(s)
    for p in range(1, min(pmax, n // 2) + 1):
        run = mx = 0
        for a, b in zip(s, s[p:]):
            if a == b:
                run += 1
                if run > mx: mx = run
            else:
                run = 0
        P = p * math.ceil(minlen / p)
        if mx >= P:
            c = mx // P + 1
            if c > best[0]: best = (c, P)
    return best

def bad_frac(s):
    if not s: return 0.0
    bad = sum(1 for ch in s if ch == '\ufffd' or (unicodedata.category(ch) in ('Cc', 'Cs', 'Co', 'Cn') and ch not in '\n\r\t'))
    return bad / len(s)

def json_ok(s):
    s = s.split('</think>')[-1].strip()
    m = re.search(r'```(?:json)?\s*(.*?)```', s, re.S)
    if m: s = m.group(1)
    i = min([k for k in (s.find('['), s.find('{')) if k >= 0], default=-1)
    if i < 0: return False
    try:
        json.JSONDecoder().raw_decode(s[i:]); return True
    except Exception:
        return False

def answer_checks(name, answer):
    """Cheap checks that the answer (after any thinking block) is right/complete. Returns a list of flags."""
    f = []
    if name == 'math' and MATH_ANSWER not in answer.replace(',', ''): f.append('MATH_ANSWER_MISSING')
    if name == 'json' and not json_ok(answer): f.append('JSON_INVALID')
    if name == 'logic':
        a = answer.lower()
        verb = r"(pick|take|draw|choose|select|reach into|open)"
        if not (re.search(verb + r"[^\n]{0,80}mixed", a) or re.search(r"mixed[^\n]{0,80}" + verb, a)):
            f.append('LOGIC_NO_MIXED')
    if name == 'list':
        nums = [int(m.group(1)) for m in re.finditer(r'(?m)^\s*(?:\*\*)?(\d{1,3})[.)]', answer)]
        if sorted(set(nums)) != list(range(1, 41)) or len(nums) != 40: f.append('LIST_NOT_40(%d numbered lines)' % len(nums))
    if name == 'translate':
        langs = [('french', 'français', 'francais'), ('spanish', 'español', 'espanol'), ('german', 'deutsch')]
        a = answer.lower()
        n = sum(any(w in a for w in ws) for ws in langs)
        if n < 3: f.append('TRANSLATE_SECTIONS(%d of 3)' % n)
    return f

def sanity(part, name, text, meta):
    flags = []
    c, L = loop_score(text)
    if c > 6: flags.append('LOOP(%dx%d chars)' % (c, L))
    b = bad_frac(text)
    if b > 0.001: flags.append('BADCHARS(%.2f%%)' % (100 * b))
    if len(text.strip()) < 2 and name != 'q0-read': flags.append('EMPTY')
    # the reply proper: after the thinking block, if there is one
    unfinished = False
    if '</think>' in text: answer = text.split('</think>')[-1]
    elif meta.get('think_open') or '<think>' in text: answer = ''; unfinished = True; flags.append('THINK_UNFINISHED')
    else: answer = text
    if part in ('gen', 'answers') and not unfinished: flags += answer_checks(name, answer)
    if part == 'needle' and name != 'q0-read' and not meta.get('found'): flags.append('NEEDLE_MISSING')
    stop = meta.get('stop_type') or ('eos' if meta.get('stopped_eos') else 'limit' if meta.get('stopped_limit') else '?')
    return flags, stop, c

# ---------------------------------------------------------------- summary
NO_HEAD = os.environ.get('VALIDATE_NO_HEAD') == '1'

def expected(part, builds):
    """(build, mode, name) for every output this part should produce (no head mode with NO_HEAD)."""
    if part == 'gen': return [(b, m, n) for b in builds for m in (('plain',) if NO_HEAD else ('plain', 'head')) for n, _ in GEN]
    if part == 'answers': return [(b, 'plain', n) for b in builds for n, _ in GEN]
    if part == 'needle': return [(b, 'plain', n) for b in builds for n in ['q0-read'] + ['q%d-%d%%' % (i, round(f * 100)) for i, (f, _, _, _) in enumerate(NEEDLES, 1)]]
    if part == 'seed': return [(b, 'plain', n) for b in builds for n, _ in SEED]
    if part == 'chat': return [(b, 'plain', 'turn%d' % i) for b in builds for i in range(1, len(CHAT) + 1)]
    return []

KLD_START = 'chunk             PPL'
def kld_block(path):
    """The statistics text of a llama-perplexity --kl-divergence log: per-chunk table through 'Same top p', or None."""
    try: s = open(path, encoding='utf-8', errors='replace').read()
    except Exception: return None
    i = s.find(KLD_START)
    j = s.find('Same top p:', i if i >= 0 else 0)
    if i < 0 or j < 0: return None
    return s[i:s.index('\n', j) if '\n' in s[j:] else len(s)]

def summary(out, ref, parts, builds):
    parts = parts.split()
    lines = []; diffs = []; missing = []; flagged = []; tpass = 0
    P = lambda s='': lines.append(s)
    P('LONG VALIDATION SUMMARY   reference = %s   builds = %s   parts = %s' % (ref, ' '.join(builds), ' '.join(parts)))
    P('head: not run (NO_HEAD: gen compared in plain mode only)' if NO_HEAD else 'head: run (gen in plain and head mode)')
    for n in filter(None, os.environ.get('VALIDATE_NOTES', '').split('|')): P('note: ' + n)
    P('Identity = same text, tokens_predicted and stop_type as the reference build in the same mode (needle read:')
    P('also the same top-20 probabilities). Sanity flags are reported only.')
    for part in ('gen', 'answers', 'needle', 'seed', 'chat'):
        if part not in parts: continue
        P(); P('== %s' % part)
        npass = nfail = nmiss = 0
        exp = expected(part, builds)
        modes_names = []
        for b, mode, name in exp:
            if (mode, name) not in modes_names: modes_names.append((mode, name))
        def load(b, mode, name):
            base = '%s/texts/%s/%s__%s__%s' % (out, part, b, mode, name)
            if not (os.path.exists(base + '.txt') and os.path.exists(base + '.json')): return None
            return (open(base + '.txt', encoding='utf-8', errors='surrogatepass').read(), json.load(open(base + '.json')))
        for mode, name in modes_names:
            R = load(ref, mode, name)
            for b in builds:
                got = load(b, mode, name)
                if got is None:
                    missing.append('%s %s %s %s: no output' % (part, b, mode, name)); nmiss += 1
                    P('  %-5s %-12s %-14s MISSING' % (mode, name, b)); continue
                text, meta = got
                flags, stop, c = sanity(part, name, text, meta)
                empty = (meta.get('tokens_predicted') or 0) == 0 or (not text.strip() if name != 'q0-read' else not meta.get('probs'))
                if b == ref:
                    ident = 'reference' + (' (EMPTY)' if empty else '')
                    if empty: missing.append('%s %s %s %s: reference output is empty' % (part, b, mode, name))
                elif R is None:
                    ident = 'NO REFERENCE'; missing.append('%s %s %s %s: reference missing' % (part, b, mode, name)); nmiss += 1
                else:
                    rt, rm = R
                    same_text = text == rt
                    same_meta = (meta.get('tokens_predicted') == rm.get('tokens_predicted') and meta.get('stop_type') == rm.get('stop_type')
                                 and json.dumps(meta.get('probs'), sort_keys=True) == json.dumps(rm.get('probs'), sort_keys=True))
                    if same_text and same_meta:
                        if empty or (rm.get('tokens_predicted') or 0) == 0 or not rt.strip():
                            ident = 'PASS-EMPTY'; nmiss += 1; missing.append('%s %s %s %s: PASS-EMPTY (both empty, nothing compared)' % (part, b, mode, name))
                        else: ident = 'PASS'; npass += 1
                    elif same_text:
                        what = []
                        if meta.get('tokens_predicted') != rm.get('tokens_predicted'): what.append('tokens %s vs %s' % (meta.get('tokens_predicted'), rm.get('tokens_predicted')))
                        if meta.get('stop_type') != rm.get('stop_type'): what.append('stop %s vs %s' % (meta.get('stop_type'), rm.get('stop_type')))
                        if json.dumps(meta.get('probs'), sort_keys=True) != json.dumps(rm.get('probs'), sort_keys=True): what.append('probabilities differ')
                        ident = 'FAIL (%s)' % ', '.join(what); nfail += 1
                        diffs.append('%s %s %s %s: same text but %s' % (part, b, mode, name, ', '.join(what)))
                    else:
                        k = next((i for i, (x, y) in enumerate(zip(text, rt)) if x != y), min(len(text), len(rt)))
                        ident = 'FAIL (differs from char %d)' % k; nfail += 1
                        diffs.append('%s %s %s %s: differs from %s at char %d of %d' % (part, b, mode, name, ref, k, len(rt)))
                extra = ''
                if part in ('chat', 'needle') and meta.get('reread') is not None: extra = ' re-read %s' % meta['reread']
                P('  %-5s %-12s %-14s %-28s %6d chars %4s tok stop=%-5s loop=%-2d%s  %s' % (mode, name, b, ident, len(text), meta.get('tokens_predicted'), stop, c, extra, ' '.join(flags) or 'ok'))
                if flags: flagged.append('%s %s %s %s: %s' % (part, b, mode, name, ' '.join(flags)))
        P('  identity: %d PASS, %d FAIL, %d missing/empty' % (npass, nfail, nmiss)); tpass += npass
        if part == 'gen':
            for b in builds:
                same = tot = 0
                for n, _ in GEN:
                    h, p = load(b, 'head', n), load(b, 'plain', n)
                    if h and p: tot += 1; same += h[0] == p[0]
                if tot: P('  info: %s with head gives the same text as plain in %d of %d prompts (not required to match)' % (b, same, tot))
        if part == 'needle':
            for b in builds:
                f = '%s/texts/needle-read-%s.json' % (out, b)
                if os.path.exists(f):
                    d = json.load(open(f)); P('  read speed %-14s %s tokens at %.1f tokens/s' % (b, d.get('read_tokens'), d.get('read_tps') or float('nan')))
    if 'kld' in parts:
        P(); P('== kld (each build vs the reference run against its own base file; whole statistics block must match)')
        notes = sorted(glob.glob('%s/logs/kld-SKIPPED-*.txt' % out) + glob.glob('%s/logs/kld-FAILED-*.txt' % out))
        for f in notes:
            P('  ' + open(f).read().strip().splitlines()[0])
        cpath = '%s/logs/kldcontrol-%s.log' % (out, ref)
        cb = kld_block(cpath)
        g = lambda pat, s: (re.search(pat, s).group(1) if s and re.search(pat, s) else None)
        if cb is None:
            P('  control (%s vs itself): no result' % ref)
        else:
            P('  control (%s vs itself, the floor from 16-bit rounding): mean KLD %s  max KLD %s  same top token %s%%' % (
                ref, g(r'Mean\s+KLD:\s+([-0-9.e+]+)', cb), g(r'Maximum KLD:\s+([-0-9.e+]+)', cb), g(r'Same top p:\s+([-0-9.e+]+)', cb)))
        for b in builds[1:]:
            bb = kld_block('%s/logs/kld-%s.log' % (out, b))
            if cb is None or bb is None:
                why = 'no KLD result (skipped or failed, see above / logs/kld-%s.log)' % b if bb is None else 'no control result'
                P('  %-14s MISSING: %s' % (b, why)); missing.append('kld %s: %s' % (b, why)); continue
            mean, mx, top = g(r'Mean\s+KLD:\s+([-0-9.e+]+)', bb), g(r'Maximum KLD:\s+([-0-9.e+]+)', bb), g(r'Same top p:\s+([-0-9.e+]+)', bb)
            if bb == cb:
                P('  %-14s mean KLD %s  max KLD %s  same top token %s%%   PASS (statistics identical to the control)' % (b, mean, mx, top)); tpass += 1
            else:
                bl, cl = bb.splitlines(), cb.splitlines()
                k = next((i for i, (x, y) in enumerate(zip(bl, cl)) if x != y), min(len(bl), len(cl)))
                P('  %-14s mean KLD %s  max KLD %s  same top token %s%%   FAIL (statistics differ from the control at line %d)' % (b, mean, mx, top, k + 1))
                P('      control: %s' % (cl[k].strip() if k < len(cl) else '(end)'))
                P('      %-7s: %s' % (b[:7], bl[k].strip() if k < len(bl) else '(end)'))
                diffs.append('kld %s: statistics differ from the control (mean %s max %s same-top %s%%)' % (b, mean, mx, top))
    sf = sorted(glob.glob('%s/logs/server-FAILED-*.txt' % out))
    if sf:
        P(); P('== server start failures (%d; their outputs are counted as missing above)' % len(sf))
        for f in sf: P('  ' + (open(f, errors='replace').read().strip().splitlines() or ['?'])[0])
    P(); P('== sanity flags (%d)' % len(flagged))
    for x in flagged: P('  ' + x)
    if missing:
        P(); P('== missing / incomplete (%d)' % len(missing))
        for x in missing: P('  ' + x)
    P()
    if NO_HEAD: P('head: not run')
    if diffs:
        P('OVERALL: DIFFERENCES (%d)' % len(diffs) + ('   and INCOMPLETE (%d missing)' % len(missing) if missing else ''))
        for x in diffs: P('  ' + x)
    elif missing:
        P('OVERALL: INCOMPLETE (%d missing)   no difference found in what ran, but not everything ran' % len(missing))
    elif tpass == 0:
        P('OVERALL: INCOMPLETE (nothing was compared)')
    else:
        P('OVERALL: ALL IDENTICAL (%d comparisons)' % tpass)
    open('%s/SUMMARY.txt' % out, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

def findppl(root, build):
    """Path of a llama-perplexity built from exactly the same source as variants/<build>: same commit, same patch files
    (by sha256 of what was built, from manifest.json), same env, same cmake flags apart from -DLLAMA_BUILD_*."""
    vd = os.path.join(root, 'variants')
    own = os.path.join(vd, build, 'bin', 'llama-perplexity')
    if os.access(own, os.X_OK): return own
    def key(name):
        d = json.load(open(os.path.join(vd, name, 'variant.json')))
        try: man = json.load(open(os.path.join(vd, name, 'manifest.json')))
        except Exception: man = {}
        commit = str(man.get('base_commit') or d.get('base_commit', ''))[:7]
        hashes = man.get('patches')
        if hashes is None:   # not built yet: hash the patch files as they are now
            hashes = {}
            for p in d.get('patches', []):
                try: hashes[p] = hashlib.sha256(open(os.path.join(root, p), 'rb').read()).hexdigest()
                except Exception: hashes[p] = 'missing'
        flags = [f for f in d.get('cmake_flags', []) if not f.startswith('-DLLAMA_BUILD_')]
        return (commit, list(d.get('patches', [])), [hashes.get(p) for p in d.get('patches', [])], d.get('env', {}) or {}, flags)
    try: me = key(build)
    except Exception: return ''
    short = build[4:] if build.startswith('srv-') else build
    cands = ['ppl-' + short, short] + sorted(os.listdir(vd))
    for c in cands:
        b = os.path.join(vd, c, 'bin', 'llama-perplexity')
        try:
            if os.access(b, os.X_OK) and key(c) == me: return b
        except Exception: pass
    return ''

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'run': run(*a[1:])
    elif a[0] == 'summary': summary(a[1], a[2], a[3], a[4:])
    elif a[0] == 'findppl': print(findppl(a[1], a[2]))
    elif a[0] == 'kldblock': b = kld_block(a[1]); print(b if b is not None else ''); sys.exit(0 if b else 1)
PY

# ---------------------------------------------------------------- server helpers
start_server() {   # BUILDSPEC LOGNAME CTX [FLAGS...]
  local v=$1 lname=$2 ctx=$3; shift 3
  local vb=${v%%+*} ENVS=()
  local FAILF=$OUT/logs/server-FAILED-$v-$lname.txt
  if [[ $v == *+* ]]; then local ev=ENV_${v#*+}; ENVS=(${=${(P)ev}}); [[ -n $ENVS ]] || { log "$v: $ev is empty, skipped"; print -r -- "$v $lname: not started: $ev is empty" > $FAILF; return 1; }; fi
  local BIN=variants/$vb/bin/llama-server
  [[ -x $BIN ]] || { log "SKIP $v: missing $BIN"; print -r -- "$v $lname: not started: missing $BIN" > $FAILF; return 1; }
  # something else on the port would answer /health for us and both builds would be "compared" on the same server
  if port_busy; then log "SKIP $v $lname: port $PORT is already in use:"; lsof -nP -iTCP:$PORT -sTCP:LISTEN | tee -a $OUT/RUN.txt; print -r -- "$v $lname: not started: port $PORT already in use" > $FAILF; return 1; fi
  env $ENVS $BIN -m $M -ngl 99 -c $ctx -np 1 --port $PORT --host 127.0.0.1 --no-webui --slot-save-path $OUT/slots "$@" > $OUT/logs/server-$v-$lname.log 2>&1 &
  SPID=$!
  local i ok=0
  for i in {1..900}; do
    kill -0 $SPID 2>/dev/null || break
    curl -fsS --max-time 2 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { ok=1; break; }
    sleep 1
  done
  if (( ok )) && kill -0 $SPID 2>/dev/null; then
    local mp=$(curl -fsS --max-time 5 http://127.0.0.1:$PORT/props 2>/dev/null | python3 -I -c 'import json,sys; print(json.load(sys.stdin).get("model_path",""))' 2>/dev/null)
    [[ ${mp:A} == $M ]] && return 0
    log "$v $lname: the server on port $PORT reports model '$mp', not $M"
    print -r -- "$v $lname: server reports model '$mp', not ${M:t}" > $FAILF
  fi
  log "$v $lname: server did not start; last log lines:"; tail -5 $OUT/logs/server-$v-$lname.log | sed 's/^/    /' | tee -a $OUT/RUN.txt
  if [[ ! -f $FAILF ]]; then
    # first and last error lines (the first usually names the cause, the last says the server gave up)
    local errs=("${(@f)$(grep -E ' E |error|failed|unable|exception|out of memory|not supported|abort' $OUT/logs/server-$v-$lname.log | grep -v ' W ' | sed -E 's/^[0-9.]+ [A-Z] +//' | cut -c1-160)}")
    local why=${errs[1]}; (( $#errs > 1 )) && why="$errs[1] ... $errs[-1]"
    [[ -n $why ]] || why=$(tail -1 $OUT/logs/server-$v-$lname.log | cut -c1-200)
    print -r -- "$v $lname: server did not start: ${why:-no log output} (logs/server-$v-$lname.log)" > $FAILF
  fi
  stop_server; return 1
}
stop_server() { [[ -n $SPID ]] && { kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; }; SPID=""; sleep 2; }
drive() { python3 -I $OUT/drive.py run $OUT $PORT $1 $2 $3 $QUICK $DOC $DEPTH ${THINK:-default} 2>&1 | tee -a $OUT/logs/$4.log $OUT/RUN.txt; }
envs_of() { ENVS=(); [[ $1 == *+* ]] && { local ev=ENV_${1#*+}; ENVS=(${=${(P)ev}}); }; }

log "LONG VALIDATION  $(date)  model ${M:t}  head $( ((NO_HEAD)) && print 'none (NO_HEAD, head runs skipped)' || print ${HEAD:t})  builds: $BUILDS (reference $REF)  parts: $PARTS  QUICK=$QUICK"
log "  host $(hostname -s)  gen tokens $( ((QUICK)) && print 150 || print 2000)  answers tokens $( ((QUICK)) && print 400 || print 2000)  needle depth $DEPTH  kld -c $KLD_CTX --chunks $KLD_CHUNKS"
for n in $NOTES; do log "  note: $n"; done
[[ -x variants/${REF%%+*}/bin/llama-server ]] || { log "reference build $REF has no llama-server; stopping"; exit 2; }

for v in $BUILDS; do
  # plain server, small context: gen (plain), answers, seed, chat
  T=(); has gen && T+=gen; has answers && T+=answers; has seed && T+=seed; has chat && T+=chat
  if (( $#T )); then
    log "\n-- $v plain: ${(j:,:)T}"
    if start_server $v plain $SMALL_CTX; then drive $v plain ${(j:,:)T} plain-$v; stop_server; fi
  fi
  if has gen && (( ! NO_HEAD )); then
    log "\n-- $v with MTP head: gen"
    if start_server $v head $SMALL_CTX "${SPEC[@]}"; then drive $v head gen gen-head-$v; stop_server; fi
  fi
  if has needle; then
    log "\n-- $v plain: needle at depth $DEPTH"
    if start_server $v needle $((DEPTH + 4096)); then drive $v plain needle needle-$v; stop_server; fi
    rm -f $OUT/slots/*.bin(N)
  fi
done

if has kld; then
  log "\n-- kld: -c $KLD_CTX --chunks $KLD_CHUNKS on $DOC"
  mkdir -p $OUT/kld
  RB=${REF%%+*}
  RP=$(python3 -I $OUT/drive.py findppl $ROOT $RB)
  # which builds have a llama-perplexity from their exact source?
  typeset -A OPS
  for v in ${BUILDS[2,-1]}; do
    vb=${v%%+*}; OP=$(python3 -I $OUT/drive.py findppl $ROOT $vb)
    if [[ -z $OP ]]; then
      { print "SKIPPED: no llama-perplexity built from the same source as $vb."
        print "  To add one (on a machine with the llama.cpp source at the base commit and cmake), from the project folder:"
        print "  mkdir -p variants/ppl-${vb#srv-} && python3 -I -c \"import json; d=json.load(open('variants/$vb/variant.json')); d['description']='llama-perplexity built from the same source as $vb'; d['targets']=['llama-perplexity']; d['cmake_flags']=[]; json.dump(d, open('variants/ppl-${vb#srv-}/variant.json','w'), indent=2)\" && python3 -I tools/variant.py build ppl-${vb#srv-}"
      } > $OUT/logs/kld-SKIPPED-$vb.txt
      log "  SKIP $v: $(head -1 $OUT/logs/kld-SKIPPED-$vb.txt)"; sed 1d $OUT/logs/kld-SKIPPED-$vb.txt | tee -a $OUT/RUN.txt
    else
      OPS[$v]=$OP
    fi
  done
  # base file: chunks * (ctx/2) tokens * n_vocab (<= 262144) * 2 bytes
  need=$(( KLD_CHUNKS * KLD_CTX / 2 * 262144 * 2 / 1024 / 1024 / 1024 + 1 ))
  free=$(df -g $OUT | awk 'NR==2{print $4}')
  if [[ -z $RP ]]; then
    print "SKIPPED: no llama-perplexity for reference $RB" > $OUT/logs/kld-SKIPPED-$RB.txt
    log "  SKIP: no llama-perplexity for reference $RB"
  elif (( ! ${#OPS} )); then
    log "  SKIP: no build to compare"
  elif (( free < need + 2 )); then
    print "SKIPPED: the KLD base file needs up to about $need GB and only $free GB are free (lower KLD_CHUNKS/KLD_CTX)" > $OUT/logs/kld-SKIPPED-space.txt
    log "  SKIP: $(cat $OUT/logs/kld-SKIPPED-space.txt)"
  else
    log "  reference perplexity binary: $RP"
    log "  base logits with $REF (up to about $need GB, deleted afterwards)"
    envs_of $REF
    if ! env $ENVS $RP -m $M -f $DOC -c $KLD_CTX --chunks $KLD_CHUNKS -ngl 99 --kl-divergence-base $OUT/kld/base.kld > $OUT/logs/kldbase-$REF.txt 2>&1; then
      print "FAILED: the KLD base run with $REF failed (see logs/kldbase-$REF.txt)" > $OUT/logs/kld-FAILED-base.txt
      log "  base run failed; see logs/kldbase-$REF.txt"; tail -3 $OUT/logs/kldbase-$REF.txt | tee -a $OUT/RUN.txt
    else
      # control: the reference against its own base file. Not 0 (the base file rounds log-probs to 16 bits);
      # every other build must print exactly the same statistics.
      log "  control: $REF against its own base file"
      env $ENVS $RP -m $M -f $DOC -c $KLD_CTX --chunks $KLD_CHUNKS -ngl 99 --kl-divergence-base $OUT/kld/base.kld --kl-divergence > $OUT/logs/kldcontrol-$REF.log 2>&1 \
        || print "FAILED: the KLD control run with $REF failed (see logs/kldcontrol-$REF.log)" > $OUT/logs/kld-FAILED-control.txt
      grep -E "Mean +KLD|Maximum KLD|Same top p:" $OUT/logs/kldcontrol-$REF.log | sed 's/^/    /' | tee -a $OUT/RUN.txt
      for v in ${(k)OPS}; do
        log "  $v: $OPS[$v]"
        envs_of $v
        env $ENVS $OPS[$v] -m $M -f $DOC -c $KLD_CTX --chunks $KLD_CHUNKS -ngl 99 --kl-divergence-base $OUT/kld/base.kld --kl-divergence > $OUT/logs/kld-$v.log 2>&1 \
          || print "FAILED: the KLD run with $v failed (see logs/kld-$v.log)" > $OUT/logs/kld-FAILED-$v.txt
        grep -E "Mean +KLD|Maximum KLD|Same top p:" $OUT/logs/kld-$v.log | sed 's/^/    /' | tee -a $OUT/RUN.txt
      done
    fi
  fi
fi

log "\n================================================================"
VALIDATE_NO_HEAD=$NO_HEAD VALIDATE_NOTES="${(j:|:)NOTES}" python3 -I $OUT/drive.py summary $OUT $REF "$PARTS" $BUILDS 2>&1 | tee -a $OUT/RUN.txt
print "\nAll output in $OUT  (SUMMARY.txt, RUN.txt, texts/, logs/)"
