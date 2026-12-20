import { afterEach, describe, expect, test, vi } from 'vitest';
import { autonomousAPI } from './api';

const SESSION = 'goal 2026/x';
const ENCODED = encodeURIComponent(SESSION);

function stubFetch(body = {}) {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(body), { status: 200 })));
}

describe('session-scoped Autonomous API routes', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  test('omits session_id when no session is given', async () => {
    stubFetch();
    await autonomousAPI.getProofs();
    await autonomousAPI.getProof('proof_001');
    await autonomousAPI.getBrainstorm('topic_1');
    await autonomousAPI.deleteBrainstorm('topic_1');
    const urls = fetch.mock.calls.map(([url]) => url);
    expect(urls.every((url) => !url.includes('session_id'))).toBe(true);
    expect(urls[3]).toMatch(/\/auto-research\/brainstorm\/topic_1\?confirm=true$/);
  });

  test('appends session_id to brainstorm and proof routes', async () => {
    stubFetch();
    await autonomousAPI.getBrainstorm('topic_1', SESSION);
    await autonomousAPI.deleteBrainstorm('topic_1', SESSION);
    await autonomousAPI.getProofs('autonomous', SESSION);
    await autonomousAPI.getNovelProofs('autonomous', SESSION);
    await autonomousAPI.getProofGraph('autonomous', SESSION);
    await autonomousAPI.getProof('proof_001', 'autonomous', SESSION);
    await autonomousAPI.getProofDependencies('proof_001', 'autonomous', SESSION);
    await autonomousAPI.getProofCertificate('proof_001', 'autonomous', SESSION);
    await autonomousAPI.getProofLeanSource('proof_001', 'autonomous', SESSION);
    await autonomousAPI.getProofNoveltyGroup('proof_001', 'autonomous', SESSION);
    await autonomousAPI.getMasterProofBundle('proof_001', 'autonomous', SESSION);
    const urls = fetch.mock.calls.map(([url]) => url);
    expect(urls[0]).toMatch(new RegExp(`/auto-research/brainstorm/topic_1\\?session_id=${ENCODED}$`));
    expect(urls[1]).toMatch(new RegExp(`/auto-research/brainstorm/topic_1\\?confirm=true&session_id=${ENCODED}$`));
    expect(fetch.mock.calls[1][1]).toMatchObject({ method: 'DELETE' });
    expect(urls[2]).toMatch(new RegExp(`/proofs\\?session_id=${ENCODED}$`));
    expect(urls[3]).toMatch(new RegExp(`/proofs/novel\\?session_id=${ENCODED}$`));
    expect(urls[4]).toMatch(new RegExp(`/proofs/graph\\?session_id=${ENCODED}$`));
    expect(urls[5]).toMatch(new RegExp(`/proofs/proof_001\\?session_id=${ENCODED}$`));
    expect(urls[6]).toMatch(new RegExp(`/proofs/proof_001/dependencies\\?session_id=${ENCODED}$`));
    expect(urls[7]).toMatch(new RegExp(`/proofs/proof_001/certificate\\?session_id=${ENCODED}$`));
    expect(urls[8]).toMatch(new RegExp(`/proofs/proof_001/certificate\\.lean\\?session_id=${ENCODED}$`));
    expect(urls[9]).toMatch(new RegExp(`/proofs/proof_001/novelty-group\\?session_id=${ENCODED}$`));
    expect(urls[10]).toMatch(new RegExp(`/proofs/proof_001/master-proof\\?session_id=${ENCODED}$`));
  });

  test('keeps scope before session_id for a non-autonomous scope', async () => {
    stubFetch();
    await autonomousAPI.getProofs('manual', SESSION);
    expect(fetch.mock.calls[0][0]).toMatch(new RegExp(`/proofs\\?scope=manual&session_id=${ENCODED}$`));
  });

  test('appends session_id to live-context mutations', async () => {
    stubFetch({ success: true });
    await autonomousAPI.updateProofLiveContext({
      proofId: 'proof_001', status: 'pruned', runId: 'run', proofSetRevision: 1, reason: '', sessionId: SESSION,
    });
    await autonomousAPI.updateProofLiveContextBulk({ proofSetRevision: 1, items: [], sessionId: SESSION });
    await autonomousAPI.updateProofLiveContextBulk({ proofSetRevision: 1, items: [] });
    const urls = fetch.mock.calls.map(([url]) => url);
    expect(urls[0]).toMatch(new RegExp(`/proofs/proof_001/live-context\\?session_id=${ENCODED}$`));
    expect(urls[1]).toMatch(new RegExp(`/proofs/live-context/bulk\\?session_id=${ENCODED}$`));
    expect(urls[2]).toMatch(/\/proofs\/live-context\/bulk$/);
    expect(JSON.parse(fetch.mock.calls[0][1].body)).not.toHaveProperty('session_id');
  });
});
