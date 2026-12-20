/**
 * Bind the Autonomous API to one Autonomous session (an earlier 24/7 Director
 * episode), so BrainstormList, PaperLibrary and MathematicalProofs render that
 * session with the same code they use for the current episode.
 *
 * Rebound methods (everything else passes through to the base API):
 *   getBrainstorm(id)                  -> getBrainstorm(id, sessionId)
 *   deleteBrainstorm(id)               -> deleteBrainstorm(id, sessionId)
 *   getAutonomousPaper(id), getPaper   -> getHistoryPaper(sessionId, id)
 *   deletePaper(id)                    -> deleteHistoryPaper(sessionId, id)
 *   deleteAllPrunedPapers()            -> deleteAllPrunedPapers(sessionId)
 *   getPaperCritiques(id)              -> getHistoryPaperCritiques(sessionId, id)
 *   generatePaperCritique(id, p, cfg)  -> generateHistoryPaperCritique(sessionId, id, p, cfg)
 *   getCurrentSession()                -> { is_active: true, session_id: sessionId }
 *   getBrainstorms() / getPapers()     -> this session's lists (options loaders or preloaded lists)
 *   getProofs, getNovelProofs, getProof, getProofDependencies, getProofGraph,
 *   getProofCertificate, getProofLeanSource, getProofNoveltyGroup,
 *   getMasterProofBundle               -> same method with sessionId as the last argument
 *   updateProofLiveContext, updateProofLiveContextBulk -> same method with { sessionId }
 *
 * An empty sessionId returns the base API unchanged (the active session).
 */

const PROOF_METHODS_WITH_ID = [
  'getProof',
  'getProofDependencies',
  'getProofCertificate',
  'getProofLeanSource',
  'getProofNoveltyGroup',
  'getMasterProofBundle',
];

const PROOF_METHODS_SCOPE_ONLY = ['getProofs', 'getNovelProofs', 'getProofGraph'];

const LIVE_CONTEXT_METHODS = ['updateProofLiveContext', 'updateProofLiveContextBulk'];

function listLoader(loader, preloaded, key) {
  if (typeof loader === 'function') {
    return async () => loader();
  }
  return async () => ({ [key]: Array.isArray(preloaded) ? preloaded : [] });
}

export function makeSessionScopedAutonomousApi(baseApi, sessionId, options = {}) {
  if (!sessionId) {
    return baseApi;
  }
  const {
    brainstorms = null,
    papers = null,
    getBrainstorms = null,
    getPapers = null,
  } = options;

  const scoped = {
    ...baseApi,
    getBrainstorm: (topicId) => baseApi.getBrainstorm(topicId, sessionId),
    deleteBrainstorm: (topicId) => baseApi.deleteBrainstorm(topicId, sessionId),
    getAutonomousPaper: (paperId) => baseApi.getHistoryPaper(sessionId, paperId),
    getPaper: (paperId) => baseApi.getHistoryPaper(sessionId, paperId),
    deletePaper: (paperId) => baseApi.deleteHistoryPaper(sessionId, paperId),
    deleteAllPrunedPapers: () => baseApi.deleteAllPrunedPapers(sessionId),
    getPaperCritiques: (paperId) => baseApi.getHistoryPaperCritiques(sessionId, paperId),
    generatePaperCritique: (paperId, customPrompt = null, validatorConfig = null) => (
      baseApi.generateHistoryPaperCritique(sessionId, paperId, customPrompt, validatorConfig)
    ),
    getCurrentSession: async () => ({ is_active: true, session_id: sessionId }),
    getBrainstorms: listLoader(getBrainstorms, brainstorms, 'brainstorms'),
    getPapers: listLoader(getPapers, papers, 'papers'),
  };

  PROOF_METHODS_WITH_ID.forEach((name) => {
    scoped[name] = (proofId, scope = 'autonomous') => baseApi[name](proofId, scope, sessionId);
  });
  PROOF_METHODS_SCOPE_ONLY.forEach((name) => {
    scoped[name] = (scope = 'autonomous') => baseApi[name](scope, sessionId);
  });
  LIVE_CONTEXT_METHODS.forEach((name) => {
    scoped[name] = (request = {}) => baseApi[name]({ ...request, sessionId });
  });

  return scoped;
}
