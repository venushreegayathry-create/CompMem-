from flask import Flask, render_template, request, jsonify
from pathlib import Path
import os, time, json, urllib.request, urllib.error
from compmem_core import CompMem, MODEL

app = Flask(__name__)
mem = CompMem()
MODEL_NAME = os.getenv('COMPMEM_MODEL', MODEL)
OLLAMA_CHAT = os.getenv('OLLAMA_CHAT_URL', 'http://localhost:11434/api/chat')
history = []

@app.get('/')
def index():
    return render_template('index.html', model=MODEL_NAME)

@app.get('/api/status')
def status():
    try:
        req=urllib.request.Request('http://localhost:11434/api/tags')
        with urllib.request.urlopen(req, timeout=3) as r: data=json.loads(r.read())
        names=[m.get('name','') for m in data.get('models',[])]
        return jsonify(ok=True, model=MODEL_NAME, model_available=any(n==MODEL_NAME or n.startswith(MODEL_NAME.split(':')[0]+':') for n in names), memories=len(mem.items))
    except Exception as e:
        return jsonify(ok=False, model=MODEL_NAME, model_available=False, memories=len(mem.items), error=str(e))

@app.post('/api/chat')
def chat():
    global history
    data=request.get_json(force=True); user=(data.get('message') or '').strip()
    if not user: return jsonify(error='Please enter a message.'), 400
    t0=time.perf_counter(); recalled=mem.search(user); retrieval=time.perf_counter()-t0
    context='\n'.join(f'- {x["text"]}' for x in recalled)
    messages=[{'role':'system','content':('You are CompMem, a helpful long-term-memory chatbot. Use recalled memories only when relevant. '
        'If the information is not available, be transparent and do not invent it.\nRecalled memories:\n'+(context or '(none)'))}]
    messages.extend(history[-8:]); messages.append({'role':'user','content':user})
    payload=json.dumps({'model':MODEL_NAME,'messages':messages,'stream':False,'options':{'temperature':0.2,'num_predict':180}}).encode()
    req=urllib.request.Request(OLLAMA_CHAT,data=payload,headers={'Content-Type':'application/json'})
    start=time.perf_counter()
    try:
        with urllib.request.urlopen(req,timeout=180) as r: result=json.loads(r.read())
        answer=result.get('message',{}).get('content','').strip()
    except Exception as e:
        return jsonify(error=f'Could not reach the local model. Check that Ollama is running and that `{MODEL_NAME}` is installed. Details: {e}'), 503
    generation=time.perf_counter()-start
    history.extend([{'role':'user','content':user},{'role':'assistant','content':answer}])
    mem.add(f'User: {user}\nAssistant: {answer}')
    return jsonify(answer=answer, metrics={'retrieval_seconds':round(retrieval,4),'generation_seconds':round(generation,3),'total_seconds':round(retrieval+generation,3),'retrieved':len(recalled),'memory_chunks':len(mem.items),'model':MODEL_NAME}, memories=[{'text':x['text'],'distance':x['distance']} for x in recalled])

@app.post('/api/reset-short-term')
def reset_short_term():
    global history
    history=[]
    return jsonify(ok=True)

@app.get('/api/memories')
def memories():
    return jsonify(items=[{'text':x['text'],'created':x.get('created')} for x in reversed(mem.items[-100:])], count=len(mem.items))

if __name__=='__main__':
    app.run(host='127.0.0.1',port=5000,debug=False)
