"""CompMem CPU chatbot: local Ollama LLM + 64-bit MIH conversational memory.
Run: python compmem_chat.py. Requires Ollama running with qwen2.5:0.5b pulled.
"""
import json, math, os, re, time, hashlib, urllib.request, urllib.error
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
STORE = ROOT / 'memory.json'
MODEL = os.getenv('COMPMEM_MODEL', 'qwen2.5:0.5b')
OLLAMA = os.getenv('OLLAMA_URL', 'http://localhost:11434/api/generate')
MAX_CHUNK_CHARS = 1000
MAX_MEMORIES = 512
TOP_K = 4

class BarcodeEncoder:
    """Deterministic 64-bit text encoder. Uses MiniLM when installed, otherwise lexical fallback.
    Replace projection with the trained hash head checkpoint to reproduce the trained SOW encoder.
    """
    def __init__(self):
        self.model = None
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
            rng = np.random.default_rng(2026)
            self.proj = rng.standard_normal((384, 64)).astype('float32')
            self.np = np
        except Exception:
            self.model = None
    def encode(self, text):
        if self.model is not None:
            v = self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
            bits = (v @ self.proj) >= 0
            return ''.join('1' if x else '0' for x in bits)
        # Offline fallback: 64 independently seeded feature hashes.
        words = re.findall(r"[a-z0-9']+", text.lower())
        features = set(words + ['_'.join(words[i:i+2]) for i in range(max(0,len(words)-1))])
        vals=[]
        for i in range(64):
            score=sum(1 if int(hashlib.blake2b((str(i)+f).encode(),digest_size=1).hexdigest(),16)%2 else -1 for f in features)
            vals.append('1' if score >= 0 else '0')
        return ''.join(vals)

def ham(a,b): return sum(x != y for x,y in zip(a,b))

def flips16(x):
    yield x
    for i in range(16): yield x ^ (1 << i)

class CompMem:
    def __init__(self):
        self.encoder=BarcodeEncoder(); self.items=[]; self.tables=[defaultdict(set) for _ in range(4)]
        self.load()
    def load(self):
        if STORE.exists():
            try: self.items=json.loads(STORE.read_text(encoding='utf-8'))
            except Exception: self.items=[]
        for i,item in enumerate(self.items): self._index(i,item['code'])
    def save(self): STORE.write_text(json.dumps(self.items,ensure_ascii=False,indent=2),encoding='utf-8')
    def _index(self,i,code):
        for t in range(4): self.tables[t][int(code[t*16:(t+1)*16],2)].add(i)
    def add(self,text):
        text=text.strip()
        if not text:return
        # Split into chunks up to roughly 256 word tokens.
        words=text.split()
        for start in range(0,len(words),256):
            chunk=' '.join(words[start:start+256])
            if not chunk: continue
            code=self.encoder.encode(chunk); idx=len(self.items)
            self.items.append({'text':chunk,'code':code,'created':time.time(),'keep':0.8})
            self._index(idx,code)
        if len(self.items)>MAX_MEMORIES: self.clean()
        self.save()
    def search(self,query,k=TOP_K):
        q=self.encoder.encode(query); candidates=set()
        # MIH: exact 16-bit piece and all one-bit neighbours in each table.
        for t,table in enumerate(self.tables):
            key=int(q[t*16:(t+1)*16],2)
            for probe in flips16(key): candidates.update(table.get(probe,()))
        ranked=sorted(((ham(q,self.items[i]['code']),i) for i in candidates), key=lambda x:x[0])
        # Keep candidates within total Hamming radius 7; fallback to nearest available.
        chosen=[(d,i) for d,i in ranked if d<=7][:k]
        if not chosen: chosen=ranked[:k]
        return [{'text':self.items[i]['text'],'distance':d,'match':1-d/64} for d,i in chosen]
    def clean(self):
        # SOW thresholds: discard low-keep noise; consolidate repeated crowded clusters.
        # Without a trained keep-score model, this baseline uses conservative lexical heuristics.
        kept=[]
        for item in self.items:
            words=set(re.findall(r'\w+',item['text'].lower()))
            noise=len(words)<4 or len(words & {'hello','hi','hey','thanks','okay','ok'})/max(1,len(words))>0.5
            if not noise: kept.append(item)
        self.items=kept[-MAX_MEMORIES:]
        self.tables=[defaultdict(set) for _ in range(4)]
        for i,item in enumerate(self.items): self._index(i,item['code'])
        self.save()

def ask_model(prompt):
    payload=json.dumps({'model':MODEL,'prompt':prompt,'stream':False,'options':{'temperature':0.2,'num_predict':160}}).encode()
    req=urllib.request.Request(OLLAMA,data=payload,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as r: return json.loads(r.read())['response'].strip()

def main():
    mem=CompMem(); history=[]
    print('\nCompMem CPU Chatbot | model:',MODEL)
    print('Commands: /exit, /mem, /clear | Memory persists in memory.json\n')
    while True:
        try: user=input('You: ').strip()
        except (EOFError,KeyboardInterrupt): print('\nBye!'); break
        if not user: continue
        if user=='/exit': break
        if user=='/mem': print(f'Memories stored: {len(mem.items)}'); continue
        if user=='/clear': history=[]; print('Short-term chat cleared; long-term memory retained.'); continue
        t0=time.perf_counter(); retrieved=mem.search(user); retrieval=time.perf_counter()-t0
        context='\n'.join(f'- {x["text"]}' for x in retrieved)
        prompt=('You are a helpful assistant. Use recalled memories only when relevant. '
                'If the answer is not in the conversation or memories, say you are unsure.\n'
                f'Recalled memories:\n{context or "(none)"}\n\nRecent conversation:\n' +
                '\n'.join(history[-6:]) + f'\nUser: {user}\nAssistant:')
        start=time.perf_counter()
        try: answer=ask_model(prompt)
        except Exception as e:
            print(f'\n[Model unavailable: {e}]\nInstall/start Ollama and run: ollama pull {MODEL}\n'); continue
        elapsed=time.perf_counter()-start
        print('Bot:',answer)
        print(f'[retrieved {len(retrieved)} | memory {len(mem.items)} | retrieval {retrieval:.3f}s | model+generation {elapsed:.3f}s]')
        history.extend([f'User: {user}',f'Assistant: {answer}'])
        mem.add(f'User: {user}\nAssistant: {answer}')

if __name__=='__main__': main()
