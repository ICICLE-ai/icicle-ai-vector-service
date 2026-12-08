// v2 search under load: every mode, optionally against a shared collection.
//
//   k6 run benchmark/k6/v2_search.js                          # personal collection per user
//   SHARED_COLLECTION=shared_icicle k6 run benchmark/k6/v2_search.js
//
// setup() seeds POINTS_PER_USER points per token through the batch endpoint
// (v2 collections get BM25 vectors, so keyword/hybrid work). With
// SHARED_COLLECTION set, the FIRST token must be an editor of it and seeds it;
// every token then reads it — the hot-shared-collection case.
//
// Arrival-rate executor (see mixed.js for why). Each mode gets its own Trend.

import http from 'k6/http';
import { check } from 'k6';
import { Trend, Rate, Counter } from 'k6/metrics';
import { BASE_URL, RATE, VUS, DURATION, TOP_K, FETCH_K, POINTS_PER_USER, summariseConfig } from './lib/config.js';
import { headers, checkTokenLifetime, TOKENS } from './lib/auth.js';
import { vector, chunkFor, topicFor, queryVector } from './lib/data.js';

const SHARED = __ENV.SHARED_COLLECTION || '';
const COLLECTION = SHARED || __ENV.COLLECTION || 'bench_v2';
const MIX = {
  similarity: Number(__ENV.MIX_SIMILARITY || 40),
  hybrid: Number(__ENV.MIX_HYBRID || 30),
  keyword: Number(__ENV.MIX_KEYWORD || 15),
  mmr: Number(__ENV.MIX_MMR || 15),
};
const TOTAL = Object.values(MIX).reduce((a, b) => a + b, 0);
const WORDS = ['photosynthesis', 'mitosis', 'periodic table', 'covalent bonds', 'enzymes'];

const lat = Object.fromEntries(Object.keys(MIX).map((m) => [m, new Trend(`lat_v2_${m}`, true)]));
const ok = new Rate('ok_rate');
const failed = new Counter('failed_requests');

export const options = {
  scenarios: {
    search: {
      executor: 'constant-arrival-rate',
      rate: RATE,
      timeUnit: '1s',
      duration: DURATION,
      preAllocatedVUs: VUS,
      maxVUs: VUS * 4,
    },
  },
  thresholds: {
    lat_v2_similarity: ['p(95)<500'],
    lat_v2_hybrid: ['p(95)<800'],
    lat_v2_keyword: ['p(95)<500'],
    lat_v2_mmr: ['p(95)<800'],
    ok_rate: ['rate>0.99'],
    dropped_iterations: ['count<1'],
  },
};

function seed(token, base) {
  const h = { 'X-Tapis-Token': token, 'Content-Type': 'application/json' };
  for (let start = 0; start < POINTS_PER_USER; start += 200) {
    const items = [];
    for (let i = start; i < Math.min(start + 200, POINTS_PER_USER); i++) {
      const s = base + i + 1;
      items.push({ embedding: vector(s), chunks: [chunkFor(s)], topic: topicFor(s), embedding_model: 'benchmark-synthetic' });
    }
    const r = http.post(`${BASE_URL}/v2/collections/${COLLECTION}/embeddings`, JSON.stringify({ items }), { headers: h });
    if (r.status !== 201) throw new Error(`seed failed: ${r.status} ${r.body}`);
  }
}

export function setup() {
  checkTokenLifetime(600);
  console.log(`Config: ${JSON.stringify({ ...summariseConfig(), collection: COLLECTION, shared: !!SHARED, mix: MIX })}`);
  if (SHARED) seed(TOKENS[0], 0);
  else TOKENS.forEach((t) => seed(t, 0));
}

function body(mode, iteration) {
  const q = { collection: COLLECTION, mode, top_k: TOP_K };
  if (mode !== 'keyword') q.query_embedding = queryVector(iteration, POINTS_PER_USER);
  if (mode === 'hybrid' || mode === 'keyword') q.query_text = WORDS[iteration % WORDS.length];
  if (mode === 'mmr') q.fetch_k = FETCH_K;
  if (mode === 'hybrid') q.prefetch_k = FETCH_K;
  return JSON.stringify(q);
}

export default function () {
  let roll = Math.random() * TOTAL;
  const mode = Object.keys(MIX).find((m) => (roll -= MIX[m]) < 0) || 'similarity';
  const r = http.post(`${BASE_URL}/v2/search`, body(mode, __ITER), { headers: headers(__VU), tags: { mode } });
  lat[mode].add(r.timings.duration);
  const good = check(r, { '200': (res) => res.status === 200 });
  ok.add(good);
  if (!good) failed.add(1, { status: String(r.status), mode });
}
