"""Dataset viewer: python server.py [--port 8781] [--no-browser], then http://127.0.0.1:8781 . Only this computer can open it."""
import os, sys, json, argparse, threading, webbrowser, collections, traceback, numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import data, h5view
HERE = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__))); KIND = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8'}
_busy = {}; _kept = collections.OrderedDict(); _lock = threading.Lock()
def clean(o):
    """JSON has no NaN and no numpy numbers."""
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.generic): o = o.item()
    if isinstance(o, float) and not np.isfinite(o): return None
    return o
def dumps(o): return json.dumps(clean(o), ensure_ascii=False, allow_nan=False).encode()
def packed(o, arr):
    """4 bytes length of the header, header (JSON), then the arrays, each starting on a multiple of 8 bytes."""
    head = {}; pos = 0
    for k, a in arr.items(): head[k] = [a.dtype.name, list(a.shape), pos]; pos += (a.nbytes+7)//8*8
    h = dumps(dict(info=o, arrays=head)); h += b' '*(-(len(h)+4) % 8); return b''.join([len(h).to_bytes(4, 'little'), h]+[a.tobytes()+b'\0'*(-a.nbytes % 8) for a in arr.values()])
def found(i):
    d = data.dataset(i)
    if d is None: raise KeyError('데이터셋이 없습니다.')
    return d
def index_of(i):
    """(records, None) of a dataset, or (None, progress) while they are being read in the background."""
    d = found(i)
    with _lock:
        t = _busy.get(i)
        if t is None:
            def work(q):
                try: q['rows'] = data.index(d, q['prog'])
                except Exception as e: q['error'] = f'{type(e).__name__}: {e}'; traceback.print_exc()
            t = _busy[i] = dict(prog=dict(done=0, total=0)); t['thread'] = threading.Thread(target=work, args=(t,), daemon=True); t['thread'].start()
    t['thread'].join(1.)
    if t['thread'].is_alive(): return None, t['prog']
    with _lock:
        if _busy.get(i) is t: _busy.pop(i)
    if 'error' in t: raise RuntimeError(t['error'])
    return t['rows'], None
def cached(key, make):
    with _lock:
        if key in _kept: _kept.move_to_end(key); return _kept[key]
    b = make()
    with _lock:
        _kept[key] = b
        while len(_kept) > 1 and (len(_kept) > 24 or sum(map(len, _kept.values())) > 500e6): _kept.popitem(False)
    return b
def sample(d, file, k):
    def make():
        if d['kind'] == 'cond': return packed(*data.detail(d, file, k))
        o, arr = h5view.sample(file, k); o.update(view='plain', title=d['title'], group=d['group'], i=k, file=file, shape=o['attrs'].get('filename_id', k), files=[['데이터셋', file]]); return packed(o, arr)
    return cached((d['id'], file, k, os.stat(file).st_mtime_ns), make)
def listed(x): return [v for v in x.split(',') if v]
def about(path, q):
    """The pages that look into one file of a dataset."""
    d = found(q['ds']); file = q['file']; data.check_file(d, file); i = int(q.get('i', 0)); t = q.get('t'); t = None if t in (None, '') else int(t)
    if path == '/api/sample': return sample(d, file, i), 'application/octet-stream'
    if path == '/api/field': names = listed(q['names']); v = h5view.field(file, i, names); return packed(dict(names=names, shape=list(v.shape)), dict(v=v)), 'application/octet-stream'
    if path == '/api/vars': o = h5view.table(file, i, t)
    elif path == '/api/rows': o = h5view.rows(file, i, t or 0, listed(q['names']), q.get('sort', ''), q.get('desc') == '1', int(q.get('offset', 0)), 100, int(q['node']) if q.get('node') else None)
    elif path == '/api/tree': o = h5view.tree(file, q.get('path', ''), int(q.get('offset', 0)), 50, q.get('find', ''))
    elif path == '/api/values': o = h5view.values(file, q['path'], [int(v) for v in listed(q.get('lead', ''))], int(q.get('r', 0)), int(q.get('c', 0)))
    else: return None
    return dumps(o), 'application/json; charset=utf-8'
class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(s, *a): pass
    def send(s, b, kind='application/json; charset=utf-8', code=200):
        try: s.send_response(code); s.send_header('Content-Type', kind); s.send_header('Content-Length', str(len(b))); s.send_header('Cache-Control', 'no-store'); s.end_headers(); s.wfile.write(b)
        except OSError: pass
    def do_GET(s):
        if s.headers.get('Host', '').split(':')[0] not in ('127.0.0.1', 'localhost'): return s.send(b'{}', code=403)
        u = urlparse(s.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == '/api/datasets': return s.send(dumps([{k: v for k, v in d.items() if k != 'run'} for d in data.datasets()]))
            if u.path == '/api/index':
                r, prog = index_of(q['ds'])
                if r is None: return s.send(dumps(dict(busy=True, **prog)), code=202)
                files = sorted({x[0] for x in r}); n = {f: j for j, f in enumerate(files)}; return s.send(dumps(dict(cols=data.COLS, files=files, rows=[[n[x[0]], *x[1:]] for x in r])))
            if u.path.startswith('/api/'):
                r = about(u.path, q)
                if r is None: return s.send(b'{"error": "not found"}', code=404)
                return s.send(*r)
            p = os.path.join(HERE, 'web', os.path.basename(u.path) or 'index.html')
            if os.path.isfile(p):
                with open(p, 'rb') as f: return s.send(f.read(), KIND.get(os.path.splitext(p)[1], 'application/octet-stream'))
            s.send(b'{"error": "not found"}', code=404)
        except Exception as e: traceback.print_exc(); s.send(dumps(dict(error=e.args[0] if isinstance(e, KeyError) and e.args else f'{type(e).__name__}: {e}')), code=500)
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--port', type=int, default=8781); a.add_argument('--no-browser', action='store_true'); a = a.parse_args(); url = f'http://127.0.0.1:{a.port}'
    ThreadingHTTPServer.allow_reuse_address = False
    try: srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    except OSError:
        print(f'{a.port} 포트가 이미 사용 중입니다. 뷰어가 이미 켜져 있으면 {url} 을 열고, 아니면 --port 로 다른 번호를 지정하세요.')
        if not a.no_browser: webbrowser.open(url)
        sys.exit(1)
    srv.daemon_threads = True; print(f'데이터셋 뷰어: {url}  (끄려면 이 창을 닫으세요)', flush=True)
    if not a.no_browser: webbrowser.open(url)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
