"""Measure actual CPU chatbot latency on a reproducible local test set.
Run after Ollama is installed and the selected model is pulled: python benchmark.py
"""
import csv, json, os, statistics, time
from pathlib import Path
from compmem_chat import CompMem, ask_model

TEST = [
 ('My name is Ananya and I study computer science.', 'What do I study?'),
 ('My project review is on Monday at 2 PM.', 'When is my project review?'),
 ('I prefer concise explanations with examples.', 'How do I prefer explanations?'),
 ('My favourite programming language is Python.', 'What is my favourite programming language?'),
 ('I am building a long-term memory chatbot called CompMem.', 'What chatbot am I building?'),
 ('The project uses 64-bit binary barcodes and four hash tables.', 'How many hash tables does the project use?'),
 ('The memory cleaner activates after 512 chunks.', 'When does the memory cleaner activate?'),
 ('The retrieval radius is a Hamming distance of seven bits.', 'What is the retrieval Hamming radius?'),
 ('The model is configured to run locally on CPU using Ollama.', 'Where does the language model run?'),
 ('The assistant should retrieve the four most relevant memories.', 'How many memories are retrieved?'),
]

def main():
    mem=CompMem()
    # Isolated benchmark memory so user chat history is not overwritten.
    original=mem.items[:]
    for fact,_ in TEST: mem.add(fact)
    rows=[]
    for i,(fact,q) in enumerate(TEST,1):
        t=time.perf_counter(); hits=mem.search(q); rt=time.perf_counter()-t
        prompt='Answer using the facts below. If unknown, say so.\nFacts:\n'+'\n'.join('- '+h['text'] for h in hits)+f'\nQuestion: {q}\nAnswer:'
        t=time.perf_counter(); answer=ask_model(prompt); total=time.perf_counter()-t
        rows.append({'id':i,'question':q,'retrieval_s':round(rt,6),'generation_s':round(total,6),'retrieved':len(hits),'answer':answer})
        print(f'{i:02d}/10 | retrieval {rt:.4f}s | generation {total:.3f}s | {q}')
    out=Path('cpu_benchmark_results.csv')
    with out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print('\nResults saved:',out.resolve())
    print('Mean retrieval:',round(statistics.mean(r['retrieval_s'] for r in rows),6),'s')
    print('Mean generation:',round(statistics.mean(r['generation_s'] for r in rows),3),'s')
    print('NOTE: These are measured on this computer/model run; do not substitute estimates in your report.')
    # Restore previous persistent chat memory after benchmark.
    mem.items=original; mem.tables=[__import__('collections').defaultdict(set) for _ in range(4)]
    for i,item in enumerate(original): mem._index(i,item['code'])
    mem.save()
if __name__=='__main__': main()
