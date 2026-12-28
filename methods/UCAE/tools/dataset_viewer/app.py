"""The viewer as a program: its own window, no console; closing the window ends it. build_exe.bat makes DatasetViewer.exe from this file."""
import os, sys, time, ctypes, threading, subprocess, webbrowser, urllib.request
import data
os.makedirs(data.CACHE, exist_ok=True)
if sys.stdout is None: sys.stdout = sys.stderr = open(data.CACHE+'/viewer.log', 'w', encoding='utf8', buffering=1)          # a program without a console has no output
import server
PORT = 8781; TITLE = '데이터셋 뷰어'
def running(port):
    try: return TITLE in urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f'http://127.0.0.1:{port}/', timeout=5).read().decode('utf8', 'replace')
    except (OSError, ValueError): return False
def serve():
    """Our server, or None when a viewer is already open on the usual port."""
    server.ThreadingHTTPServer.allow_reuse_address = False
    try: s = server.ThreadingHTTPServer(('127.0.0.1', PORT), server.Handler)
    except OSError:
        if running(PORT): return None
        s = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)          # another program uses the port
    s.daemon_threads = True; threading.Thread(target=s.serve_forever, daemon=True).start(); return s
def window(url):
    """Open the page in a window of its own and wait until it is closed; False when that did not work."""
    for root in (os.environ.get(k) for k in ('ProgramFiles(x86)', 'ProgramFiles', 'LOCALAPPDATA')):
        for p in ('Microsoft/Edge/Application/msedge.exe', 'Google/Chrome/Application/chrome.exe'):
            if root and os.path.isfile(f'{root}/{p}'):
                t = time.time(); subprocess.Popen([f'{root}/{p}', '--app='+url, f'--user-data-dir={data.CACHE}/window', '--no-first-run', '--no-default-browser-check', '--disable-background-mode', '--disable-component-update', '--disable-sync', '--disable-extensions', '--window-size=1680,1000']).wait()
                return time.time()-t > 5
    webbrowser.open(url); return False
if __name__ == '__main__':
    s = serve(); url = f'http://127.0.0.1:{s.server_address[1] if s else PORT}/'; print(url, 'own server' if s else 'already open')
    if not window(url) and s: ctypes.windll.user32.MessageBoxW(0, f'뷰어가 {url} 에서 켜져 있습니다.\n확인을 누르면 꺼집니다.', TITLE, 0x40)
