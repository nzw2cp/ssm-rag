
# Shared RAG pipeline: chunk ingestion, vector retrieval, model routing, and evaluation.

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import hnswlib
import numpy as np
import torch
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))


class RAG:
    def __init__(self, store=None, retriever='minilm'):
        self.store = Path(store or ROOT / 'rag_data')
        self.store.mkdir(parents=True, exist_ok=True)
        self.retriever = retriever
        self.encoder = None
        self.tokenizer = None
        self.index = None
        self.chunks = []
        self.dim = None
        self.generator = None

    def _load_encoder(self):
        if self.encoder is not None:
            return
        if self.retriever == 'minilm':
            # CPU retriever avoids competing with Falcon Mamba for GPU memory.
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(
                'sentence-transformers/all-MiniLM-L6-v2', device='cpu'
            )
            self.tokenizer = self.encoder.tokenizer
        elif self.retriever == 'mamba3':
            # Retains the original notebook's mean-pooled Mamba-3 retrieval.
            from mamba_ssm import MambaLMHeadModel
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B')
            self.encoder = MambaLMHeadModel.from_pretrained(
                'state-spaces/mamba3-siso-1.5b', device='cuda', dtype=torch.bfloat16
            ).eval()
        else:
            raise ValueError('retriever must be minilm or mamba3')

    def _tokens(self, text):
        self._load_encoder()
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def embed(self, text_or_ids):
        self._load_encoder()
        ids = self._tokens(text_or_ids) if isinstance(text_or_ids, str) else list(text_or_ids)
        if not ids:
            raise ValueError('Cannot embed empty text')
        if self.retriever == 'minilm':
            # Represent the whole chunk rather than silently truncating it.
            window = min(200, self.encoder.max_seq_length - 2)
            parts = [
                self.tokenizer.decode(ids[i:i + window], skip_special_tokens=True)
                for i in range(0, len(ids), window)
            ]
            values = self.encoder.encode(
                parts, normalize_embeddings=True, convert_to_numpy=True
            )
            vector = np.asarray(values, dtype=np.float32).mean(axis=0)
        else:
            inputs = torch.tensor([ids], device='cuda', dtype=torch.long)
            hidden = self.encoder.backbone(inputs)
            vector = hidden.float().mean(dim=1).squeeze(0).cpu().numpy()
        vector = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError('Invalid embedding')
        return vector / norm

    def ingest(self, documents, chunk_size=512, overlap=0.1):
        if chunk_size < 1 or not 0 <= overlap < 1:
            raise ValueError('Invalid chunk_size or overlap')
        if not documents:
            raise ValueError('No documents supplied')
        stride = max(1, chunk_size - round(chunk_size * overlap))
        vectors, self.chunks = [], []
        start_time = time.perf_counter()
        for title, text in documents.items():
            ids = self._tokens(text)
            digest = hashlib.sha256((title + '\0' + text).encode()).hexdigest()[:16]
            for start in range(0, len(ids), stride):
                part = ids[start:start + chunk_size]
                if not part:
                    break
                content = self.tokenizer.decode(part, skip_special_tokens=True)
                self.chunks.append({
                    'id': f'{digest}:{start}', 'title': title,
                    'start': start, 'stop': start + len(part), 'text': content,
                })
                vectors.append(self.embed(content))
                if start + chunk_size >= len(ids):
                    break

        if not vectors:
            raise ValueError('No chunks produced')
        matrix = np.stack(vectors).astype(np.float32)
        self.dim = matrix.shape[1]
        self.index = hnswlib.Index(space='cosine', dim=self.dim)
        self.index.init_index(max_elements=len(matrix), ef_construction=200, M=16)
        self.index.add_items(matrix, np.arange(len(matrix)))
        self.index.set_ef(64)
        self.index.save_index(str(self.store / 'index.bin'))
        (self.store / 'chunks.json').write_text(
            json.dumps(self.chunks, ensure_ascii=False), encoding='utf-8'
        )
        (self.store / 'config.json').write_text(json.dumps({
            'retriever': self.retriever,
            'chunk_size': chunk_size, 'overlap': overlap,
            'dimension': self.dim, 'count': len(self.chunks),
        }, indent=2), encoding='utf-8')
        print(f'Indexed {len(self.chunks)} chunks in {time.perf_counter()-start_time:.2f}s')

    def load_index(self):
        config = json.loads((self.store / 'config.json').read_text(encoding='utf-8'))
        if config['retriever'] != self.retriever:
            raise ValueError('Wrong retriever for this index. Use matching --retriever.')
        self.dim = config['dimension']
        self.chunks = json.loads((self.store / 'chunks.json').read_text(encoding='utf-8'))
        if len(self.chunks) != config['count']:
            raise ValueError('Chunk metadata mismatch')
        self.index = hnswlib.Index(space='cosine', dim=self.dim)
        self.index.load_index(str(self.store / 'index.bin'))
        self.index.set_ef(64)
        if self.index.get_current_count() != len(self.chunks):
            raise ValueError('HNSW index count mismatch')

    def retrieve(self, question, k=3):
        if self.index is None or k < 1:
            raise ValueError('Load an index and use a positive k')
        vector = self.embed(question)
        labels, distances = self.index.knn_query(
            vector.reshape(1, -1), k=min(k, len(self.chunks))
        )
        return [
            {**self.chunks[int(i)], 'distance': float(d)}
            for i, d in zip(labels[0], distances[0])
        ]

    @torch.inference_mode()
    def _mamba_answer(self, question, chunks, max_new_tokens):
        if self.retriever != 'mamba3':
            raise ValueError('Mamba-3 generation currently requires --retriever mamba3')
        context = '\n\n'.join(f"Source: {c['title']}\n{c['text']}" for c in chunks)
        prompt = f'{context}\nQuestion: {question}\nAnswer:'
        ids = torch.tensor([self._tokens(prompt)], device='cuda', dtype=torch.long)
        generated = []
        for _ in range(max_new_tokens):
            logits = self.encoder(ids, num_last_tokens=1).logits[:, -1, :]
            next_id = int(logits.argmax(-1).item())
            if next_id == self.tokenizer.eos_token_id:
                break
            generated.append(next_id)
            ids = torch.cat((ids, torch.tensor([[next_id]], device='cuda')), dim=1)
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def prepare_states(self, batch=0):
        # Precompute all Falcon states once, or first N chunks for a smoke test.
        from testing.model_wrapper import ModelWrapper
        self.generator = self.generator or ModelWrapper()
        return self.generator.prepare_states(self.chunks[:batch] if batch else self.chunks)

    def query(self, question, model='falcon', mode='baseline', k=3, max_new_tokens=64, pooling='average'):
        chunks = self.retrieve(question, k)
        if model == 'mamba3':
            if mode != 'baseline':
                raise ValueError('Mamba-3 currently supports baseline mode only')
            answer = self._mamba_answer(question, chunks, max_new_tokens)
        elif model == 'falcon':
            # A CPU retriever is recommended here to avoid loading two GPU models.
            if self.retriever == 'mamba3':
                raise RuntimeError('For Falcon queries use --retriever minilm and its own index')
            from testing.model_wrapper import ModelWrapper
            self.generator = self.generator or ModelWrapper()
            answer = self.generator.generate(question, chunks, mode, max_new_tokens, pooling)
        else:
            raise ValueError('model must be falcon or mamba3')
        return {'answer': answer, 'retrieved': chunks, 'model': model, 'mode': mode, 'pooling': pooling if mode in ('souping', 'combined') else None}

    @staticmethod
    def load_2wiki(sample=20, seed=42):
        dataset = load_dataset(
            "framolfese/2WikiMultihopQA",
            split="validation",
            cache_dir="/home/gamer/.cache/huggingface/datasets_3_2",
        )
        dataset = dataset.shuffle(seed=seed).select(range(min(sample, len(dataset))))
        documents = {}
        for row in dataset:
            for title, sentences in zip(row['context']['title'], row['context']['sentences']):
                content = ' '.join(sentences)
                key = title
                if key in documents and documents[key] != content:
                    key += ' [' + hashlib.sha256(content.encode()).hexdigest()[:8] + ']'
                documents[key] = content
        return dataset, documents

    def evaluate(self, dataset, model='falcon', mode='baseline', k=3, max_new_tokens=64, pooling='average'):
        output = []
        for i, row in enumerate(dataset, 1):
            result = self.query(row['question'], model, mode, k, max_new_tokens, pooling)
            output.append({
                'id': row['id'], 'question': row['question'], 'expected': row['answer'],
                'predicted': result['answer'], 'retrieved': result['retrieved'],
                'model': model, 'mode': mode, 'pooling': result['pooling'], 'supporting_facts': row['supporting_facts'],
            })
            print(f'{i}/{len(dataset)}: {result["answer"][:100]}', flush=True)
        return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=('ingest', 'retrieve', 'prepare', 'query', 'evaluate'), default='ingest')
    parser.add_argument('--sample', type=int, default=5)
    parser.add_argument('--question', default='What information is in the documents?')
    parser.add_argument('--store', default=str(ROOT / 'rag_data'))
    parser.add_argument('--retriever', choices=('minilm', 'mamba3'), default='minilm')
    parser.add_argument('--model', choices=('falcon', 'mamba3'), default='falcon')
    parser.add_argument('--mode', choices=('baseline', 'precog', 'souping', 'combined'), default='baseline')
    parser.add_argument('--pooling', choices=('average', 'sum', 'max'), default='average')
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--prepare-count', type=int, default=0)
    args = parser.parse_args()

    rag = RAG(args.store, args.retriever)
    if args.task == 'ingest':
        dataset, documents = rag.load_2wiki(args.sample)
        rag.ingest(documents)
        print('Example:', rag.retrieve(dataset[0]['question'], args.k))
        return

    rag.load_index()
    if args.task == 'retrieve':
        print(json.dumps(rag.retrieve(args.question, args.k), indent=2))
    elif args.task == 'prepare':
        if args.retriever != 'minilm':
            raise ValueError('Prepare Falcon states using the minilm index')
        print('New states created:', rag.prepare_states(args.prepare_count))
    elif args.task == 'query':
        print(json.dumps(rag.query(args.question, args.model, args.mode,
                                   args.k, args.max_new_tokens, args.pooling), indent=2))
    else:
        dataset, _ = rag.load_2wiki(args.sample)
        results = rag.evaluate(dataset, args.model, args.mode,
                               args.k, args.max_new_tokens, args.pooling)
        path = rag.store / f'evaluation_{args.model}_{args.mode}.json'
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Saved:', path)


if __name__ == '__main__':
    main()
