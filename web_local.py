import sys, os, time, subprocess, urllib.request, webbrowser, json
from pathlib import Path
root = Path(__file__).resolve().parent
os.chdir(root.parent)
assets = root.parent/'RAGAssets'
sys.path[:0] = [str(assets/'optimization-deps'), str(root/'course')]
os.environ['TRANSFORMERS_VERBOSITY']='error'
from demo.server import create_server
url='http://127.0.0.1:7860'
llm='http://127.0.0.1:18080'
def get(addr):
    with urllib.request.urlopen(addr,timeout=2) as r:
        return json.load(r)
def ready():
    try:
        return any(m['id']=='qwen2.5-3b' for m in get(llm+'/v1/models')['data']) and get(llm+'/health')['status']=='ok'
    except Exception:
        return False
def main():
    try:
        if get(url+'/api/health')['engine']['mode']=='live' and ready():
            webbrowser.open(url)
            return
    except Exception:
        pass
    p=None
    try:
        print('正在加载本地模型和百科知识库，请稍候…',flush=True)
        if not ready():
            with open(assets/'runtime/web-model.log','w') as log:
                p=subprocess.Popen(['RAGAssets/runtime/llama-server/llama-server.exe','--model','RAGAssets/models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf','--alias','qwen2.5-3b','--host','127.0.0.1','--port','18080','--ctx-size','4096','--n-gpu-layers','99'],stderr=log,stdout=log,creationflags=subprocess.CREATE_NO_WINDOW)
            for _ in range(90):
                if p.poll() is not None: raise RuntimeError('请检查端口 18080 和 web-model.log')
                if ready(): break
                time.sleep(1)
            else: raise TimeoutError('模型加载超时')
        with create_server(assets_dir=assets,knowledge_dir=assets/'data/cmrc2018/knowledge/smoke',llm_url=llm+'/v1/chat/completions',quiet=True) as server:
            if server.app_state.qa_engine.status()['mode']!='live': raise RuntimeError('知识库加载失败')
            print('网页已就绪',url,'  按 Ctrl+C 退出',flush=True)
            if '--no-browser' not in sys.argv: webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if p and p.poll() is None:
            p.terminate()
            p.wait()
if __name__=='__main__': main()
