import { describe, expect, it, vi } from 'vitest';
import { makeSessionScopedAutonomousApi } from './sessionScopedApi';

const SESSION = 'goal_2026-12-13_13-41_ac6d4372';

function makeBaseApi() {
  const names = [
    'getBrainstorm', 'deleteBrainstorm', 'getHistoryPaper', 'deleteHistoryPaper',
    'deleteAllPrunedPapers', 'getHistoryPaperCritiques', 'generateHistoryPaperCritique',
    'getProofs', 'getNovelProofs', 'getProofGraph', 'getProof', 'getProofDependencies',
    'getProofCertificate', 'getProofLeanSource', 'getProofNoveltyGroup', 'getMasterProofBundle',
    'updateProofLiveContext', 'updateProofLiveContextBulk', 'getProofStatus',
    'getPrunedPaperHistory', 'getPrunedHistoryPaper', 'prunePapersBatch',
    'getAutonomousPaper', 'deletePaper', 'getPaperCritiques', 'generatePaperCritique',
    'getCurrentSession', 'getBrainstorms', 'getPapers',
  ];
  return Object.fromEntries(names.map((name) => [name, vi.fn(async () => ({ from: name }))]));
}

describe('makeSessionScopedAutonomousApi', () => {
  it('returns the base API unchanged for an empty session ID', () => {
    const base = makeBaseApi();
    expect(makeSessionScopedAutonomousApi(base, '')).toBe(base);
    expect(makeSessionScopedAutonomousApi(base, null)).toBe(base);
    expect(makeSessionScopedAutonomousApi(base, undefined)).toBe(base);
  });

  it('binds brainstorm reads and deletes to the session', async () => {
    const base = makeBaseApi();
    const api = makeSessionScopedAutonomousApi(base, SESSION);
    await api.getBrainstorm('topic_1');
    await api.deleteBrainstorm('topic_1');
    expect(base.getBrainstorm).toHaveBeenCalledWith('topic_1', SESSION);
    expect(base.deleteBrainstorm).toHaveBeenCalledWith('topic_1', SESSION);
  });

  it('routes paper reads, deletes and critiques to the session history routes', async () => {
    const base = makeBaseApi();
    const api = makeSessionScopedAutonomousApi(base, SESSION);
    await api.getAutonomousPaper('paper_1');
    await api.getPaper('paper_2');
    await api.deletePaper('paper_1');
    await api.deleteAllPrunedPapers();
    await api.getPaperCritiques('paper_1');
    await api.generatePaperCritique('paper_1', 'prompt', { model: 'm' });
    await api.generatePaperCritique('paper_3');
    expect(base.getHistoryPaper).toHaveBeenNthCalledWith(1, SESSION, 'paper_1');
    expect(base.getHistoryPaper).toHaveBeenNthCalledWith(2, SESSION, 'paper_2');
    expect(base.deleteHistoryPaper).toHaveBeenCalledWith(SESSION, 'paper_1');
    expect(base.deleteAllPrunedPapers).toHaveBeenCalledWith(SESSION);
    expect(base.getHistoryPaperCritiques).toHaveBeenCalledWith(SESSION, 'paper_1');
    expect(base.generateHistoryPaperCritique).toHaveBeenNthCalledWith(1, SESSION, 'paper_1', 'prompt', { model: 'm' });
    expect(base.generateHistoryPaperCritique).toHaveBeenNthCalledWith(2, SESSION, 'paper_3', null, null);
    expect(base.getAutonomousPaper).not.toHaveBeenCalled();
    expect(base.deletePaper).not.toHaveBeenCalled();
  });

  it('reports the bound session as the current session', async () => {
    const base = makeBaseApi();
    const api = makeSessionScopedAutonomousApi(base, SESSION);
    await expect(api.getCurrentSession()).resolves.toEqual({ is_active: true, session_id: SESSION });
    expect(base.getCurrentSession).not.toHaveBeenCalled();
  });

  it('passes the session ID to every proof method', async () => {
    const base = makeBaseApi();
    const api = makeSessionScopedAutonomousApi(base, SESSION);
    for (const name of ['getProofs', 'getNovelProofs', 'getProofGraph']) {
      await api[name]('autonomous');
      expect(base[name]).toHaveBeenLastCalledWith('autonomous', SESSION);
      await api[name]();
      expect(base[name]).toHaveBeenLastCalledWith('autonomous', SESSION);
    }
    for (const name of [
      'getProof', 'getProofDependencies', 'getProofCertificate',
      'getProofLeanSource', 'getProofNoveltyGroup', 'getMasterProofBundle',
    ]) {
      await api[name]('proof_001', 'autonomous');
      expect(base[name]).toHaveBeenLastCalledWith('proof_001', 'autonomous', SESSION);
    }
    await api.updateProofLiveContext({ proofId: 'proof_001', status: 'pruned' });
    expect(base.updateProofLiveContext).toHaveBeenCalledWith({
      proofId: 'proof_001', status: 'pruned', sessionId: SESSION,
    });
    await api.updateProofLiveContextBulk({ scope: 'autonomous', proofSetRevision: 3, items: [] });
    expect(base.updateProofLiveContextBulk).toHaveBeenCalledWith({
      scope: 'autonomous', proofSetRevision: 3, items: [], sessionId: SESSION,
    });
  });

  it('serves this session\'s brainstorm and paper lists from loaders or preloaded lists', async () => {
    const base = makeBaseApi();
    const loaded = makeSessionScopedAutonomousApi(base, SESSION, {
      getBrainstorms: async () => ({ brainstorms: [{ topic_id: 't1' }] }),
      getPapers: async () => ({ papers: [{ paper_id: 'p1' }] }),
    });
    await expect(loaded.getBrainstorms()).resolves.toEqual({ brainstorms: [{ topic_id: 't1' }] });
    await expect(loaded.getPapers()).resolves.toEqual({ papers: [{ paper_id: 'p1' }] });

    const preloaded = makeSessionScopedAutonomousApi(base, SESSION, {
      brainstorms: [{ topic_id: 't2' }],
      papers: [{ paper_id: 'p2' }],
    });
    await expect(preloaded.getBrainstorms()).resolves.toEqual({ brainstorms: [{ topic_id: 't2' }] });
    await expect(preloaded.getPapers()).resolves.toEqual({ papers: [{ paper_id: 'p2' }] });

    const empty = makeSessionScopedAutonomousApi(base, SESSION);
    await expect(empty.getBrainstorms()).resolves.toEqual({ brainstorms: [] });
    await expect(empty.getPapers()).resolves.toEqual({ papers: [] });
    expect(base.getBrainstorms).not.toHaveBeenCalled();
    expect(base.getPapers).not.toHaveBeenCalled();
  });

  it('passes methods that are not session-specific through to the base API', async () => {
    const base = makeBaseApi();
    const api = makeSessionScopedAutonomousApi(base, SESSION);
    await api.getProofStatus();
    await api.getPrunedPaperHistory();
    await api.getPrunedHistoryPaper(SESSION, 'paper_1');
    await api.prunePapersBatch([{ session_id: SESSION, paper_id: 'paper_1' }]);
    expect(base.getProofStatus).toHaveBeenCalled();
    expect(base.getPrunedPaperHistory).toHaveBeenCalled();
    expect(base.getPrunedHistoryPaper).toHaveBeenCalledWith(SESSION, 'paper_1');
    expect(base.prunePapersBatch).toHaveBeenCalledWith([{ session_id: SESSION, paper_id: 'paper_1' }]);
  });
});
