import React, { useEffect, useMemo, useRef, useState } from 'react';
import './MathematicalProofs.css';
import ProofGraph from './ProofGraph';
import ProofCheckModeModal from './ProofCheckModeModal';
import ProofRunStatusControls from './ProofRunStatusControls';
import TranslationLanguageSwitch from '../translation/TranslationLanguageSwitch';
import TranslationPendingNotice from '../translation/TranslationPendingNotice';
import useTranslatedDocuments from '../../hooks/useTranslatedDocuments';
import { websocket } from '../../services/websocket';
import {
  isProofRunBusy,
  MANUAL_AGGREGATOR_PROOF_SOURCE_ID,
  MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID,
  splitSessionSourceId,
  useProofCheckRuntime,
} from '../../hooks/useProofCheckRuntime';
import { downloadTextFile } from '../../utils/downloadHelpers';
import {
  buildProofLiveContextMutation,
  classifyProofLiveContext,
  getNoveltyGroupAnchorIds,
  getNoveltyGroupSize,
  getProofLiveContextRiskWarnings,
  formatMasterProofBadge,
  getProofTranslationParts,
  isMasterProof,
} from '../../utils/proofPresentation';
import MasterProofDetails from './MasterProofDetails';
import { ProofHypothesisBadge, ProofHypothesisDetail } from './ProofHypothesisStatus';

function formatDate(isoString) {
  if (!isoString) {
    return 'Unknown';
  }
  try {
    return new Date(isoString).toLocaleString();
  } catch {
    return isoString;
  }
}

function truncate(text, maxLength = 220) {
  if (!text) {
    return '';
  }
  return text.length > maxLength ? `${text.slice(0, maxLength)}...` : text;
}

function getLeanStatusLabel(status) {
  if (!status) {
    return 'Lean 4 Starting';
  }
  if (!status.lean4_enabled) {
    return 'Lean 4 Disabled';
  }
  if (status.lsp_active) {
    return status.workspace_ready ? 'Lean 4 Ready (LSP)' : 'Lean 4 LSP Starting';
  }
  if (status.workspace_ready) {
    return 'Lean 4 Ready';
  }
  return 'Lean 4 Initializing';
}

function createEmptyGraphState() {
  return {
    loading: false,
    loaded: false,
    error: '',
    nodes: [],
    edgesMoto: [],
    edgesMathlib: [],
  };
}

function getTierBadge(proof) {
  const tier = proof.novelty_tier;
  if (tier === 'duplicate_novel') {
    return { cardClass: 'duplicate-novel', badgeClass: 'duplicate-novel', label: 'Duplicate Novel Proof' };
  }
  if (tier === 'major_mathematical_discovery') {
    return { cardClass: 'platinum', badgeClass: 'platinum', label: 'Major Mathematical Discovery' };
  }
  if (tier === 'mathematical_discovery') {
    return { cardClass: 'gold', badgeClass: 'gold', label: 'Minor Mathematical Discovery' };
  }
  if (tier === 'novel_variant') {
    return { cardClass: 'silver', badgeClass: 'silver', label: 'Novel Reformulation' };
  }
  if (tier === 'novel_formulation') {
    return { cardClass: 'bronze', badgeClass: 'bronze', label: 'Novel Formalization' };
  }
  if (proof.novel) {
    return { cardClass: 'gold', badgeClass: 'gold', label: 'Novel Proof' };
  }
  return { cardClass: 'known', badgeClass: 'known', label: 'Known Proof' };
}

function getProofTranslationKey(proofScope, proof) {
  return `proof:${proofScope}:${proof.run_id || ''}:${proof.proof_id}`;
}

function isPromptNovelProof(proof) {
  return Boolean(proof?.novel && proof?.novelty_tier !== 'duplicate_novel');
}

function isManualProofEvent(data = {}) {
  const sourceId = String(data.source_id || '');
  const trigger = String(data.trigger || '');
  return sourceId === MANUAL_AGGREGATOR_PROOF_SOURCE_ID
    || sourceId === MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID
    || sourceId.startsWith('manual_compiler_')
    || sourceId.startsWith('compiler_manual_')
    || sourceId.startsWith('compiler_aggregator_')
    || trigger.startsWith('manual_compiler');
}

/**
 * Whether a proof event is about the proof store this view shows.
 *
 * An earlier-session view (sessionId set) takes only events naming that session,
 * by `session_id` or by a `{session_id}:{item_id}` source. The current view takes
 * events naming no session or the active one; `getActiveSessionId` is asked only
 * when an event names a session.
 */
async function proofEventIsForThisStore(data, { sessionId, proofScope, getActiveSessionId }) {
  const eventSessionId = String(data?.session_id || '');
  const sourceSessionId = splitSessionSourceId(data?.source_id)?.sessionId || '';
  if (sessionId) {
    return eventSessionId === sessionId || (!eventSessionId && sourceSessionId === sessionId);
  }
  if (proofScope !== 'autonomous' || !eventSessionId) {
    return true;
  }
  if (typeof getActiveSessionId !== 'function') {
    return true;
  }
  try {
    return eventSessionId === await getActiveSessionId();
  } catch {
    return true;
  }
}

function MathematicalProofs({
  api,
  refreshToken = 0,
  selectedProofId = null,
  latestDependencyEvent = null,
  proofScope = 'autonomous',
  title = 'Mathematical Proofs',
  description = 'Lean 4 verification runs automatically after brainstorm and paper completion.',
  defaultSourceType = 'brainstorm',
  sessionId = '',
}) {
  // An earlier Autonomous session (24/7 Director episode); '' is the active store.
  const boundSessionId = proofScope === 'autonomous' && sessionId ? String(sessionId) : '';
  const [proofs, setProofs] = useState([]);
  const [proofStatus, setProofStatus] = useState(null);
  const [brainstorms, setBrainstorms] = useState([]);
  const [papers, setPapers] = useState([]);
  const [filter, setFilter] = useState('novel');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [expandedProofId, setExpandedProofId] = useState(null);
  const [manualSourceType, setManualSourceType] = useState(defaultSourceType);
  const [manualSourceId, setManualSourceId] = useState('');
  const [showProofCheckMode, setShowProofCheckMode] = useState(false);
  const [manualCheckPending, setManualCheckPending] = useState(false);
  const [manualCheckMessage, setManualCheckMessage] = useState('');
  const [dependencyStateByProofId, setDependencyStateByProofId] = useState({});
  const graphRequestRef = useRef(0);
  const appliedDependencyEventRef = useRef(null);
  const [viewMode, setViewMode] = useState('list');
  const [proofGraphState, setProofGraphState] = useState(createEmptyGraphState);
  const [proofSetRevision, setProofSetRevision] = useState(null);
  const [liveContextConfirm, setLiveContextConfirm] = useState(null);
  const [liveContextPendingId, setLiveContextPendingId] = useState(null);
  const [liveContextMessage, setLiveContextMessage] = useState('');
  const [selectedProofIds, setSelectedProofIds] = useState(() => new Set());
  const [bulkLiveContextConfirm, setBulkLiveContextConfirm] = useState(null);
  const [bulkLiveContextPending, setBulkLiveContextPending] = useState(false);
  const {
    proofStatus: sharedProofStatus,
    queueManualProofCheck,
    getSourceState,
    manualCheckEnabled,
    manualCheckReason,
    stopProofRun,
  } = useProofCheckRuntime();

  const loadProofs = async () => {
    try {
      setLoading(true);
      setError(null);
      setProofGraphState(createEmptyGraphState());

      const [proofsResult, statusResult, brainstormsResult, papersResult] = await Promise.allSettled([
        api.getProofs(proofScope),
        api.getProofStatus(),
        proofScope === 'manual' ? Promise.resolve({ brainstorms: [] }) : api.getBrainstorms(),
        proofScope === 'manual' ? Promise.resolve({ papers: [] }) : api.getPapers(),
      ]);

      if (proofsResult.status === 'fulfilled') {
        setProofs(proofsResult.value.proofs || []);
        if (Number.isInteger(proofsResult.value.proof_set_revision)) {
          setProofSetRevision(proofsResult.value.proof_set_revision);
        }
      } else if (proofsResult.reason instanceof TypeError) {
        // fetch() rejects with a TypeError only when no HTTP response arrived.
        setError('Failed to load proofs: the backend did not respond. It may be busy or restarting; use Refresh to try again.');
      } else {
        setError(`Failed to load proofs: ${proofsResult.reason?.message || 'Unknown error'}`);
      }

      if (statusResult.status === 'fulfilled') {
        setProofStatus(statusResult.value);
      }

      if (brainstormsResult.status === 'fulfilled') {
        setBrainstorms(brainstormsResult.value.brainstorms || []);
      }

      if (papersResult.status === 'fulfilled') {
        setPapers(papersResult.value.papers || []);
      }
    } catch (err) {
      setError(`Failed to load proofs: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadProofs();
  }, [refreshToken, proofScope, boundSessionId]);

  useEffect(() => {
    // Proof IDs restart in every session, so per-proof state never carries over.
    setDependencyStateByProofId({});
    setSelectedProofIds(new Set());
    setExpandedProofId(null);
    setLiveContextConfirm(null);
    setBulkLiveContextConfirm(null);
  }, [boundSessionId]);

  useEffect(() => {
    let disposed = false;
    const getActiveSessionId = typeof api.getCurrentSession === 'function'
      ? async () => {
          const session = await api.getCurrentSession();
          return session?.is_active && session?.session_id ? String(session.session_id) : '';
        }
      : null;
    const unsubscribe = websocket.on('proof_live_context_updated', async (data = {}) => {
      if (data.scope !== proofScope) return;
      const relevant = await proofEventIsForThisStore(data, {
        sessionId: boundSessionId,
        proofScope,
        getActiveSessionId,
      });
      if (!relevant || disposed) return;
      loadProofs();
      setProofGraphState(createEmptyGraphState());
      if (typeof api.refreshLatestAssistantPack === 'function') {
        api.refreshLatestAssistantPack().catch(() => {});
      }
    });
    return () => {
      disposed = true;
      unsubscribe();
    };
  }, [api, boundSessionId, proofScope]);

  useEffect(() => {
    if (!selectedProofId) {
      return;
    }
    const selectedProof = proofs.find((proof) => proof.proof_id === selectedProofId);
    if (!selectedProof) {
      return;
    }
    if (selectedProof.novelty_tier === 'duplicate_novel') {
      setFilter('duplicate_novel');
    } else if (!isPromptNovelProof(selectedProof)) {
      setFilter('all');
    } else {
      setFilter('novel');
    }
    setViewMode('list');
    setExpandedProofId(selectedProofId);
  }, [proofs, selectedProofId]);

  const expandedDependencyState = expandedProofId ? dependencyStateByProofId[expandedProofId] : null;

  useEffect(() => {
    if (!expandedProofId || !proofStatus?.lean4_enabled) {
      return;
    }
    if (expandedDependencyState?.loading || expandedDependencyState?.loaded) {
      return;
    }

    let cancelled = false;
    setDependencyStateByProofId((prev) => ({
      ...prev,
      [expandedProofId]: {
        loading: true,
        loaded: false,
        dependsOn: [],
        dependedOnBy: [],
        mathlibDependedOnBy: [],
      },
    }));

    api.getProofDependencies(expandedProofId, proofScope)
      .then((response) => {
        if (cancelled) {
          return;
        }
        setDependencyStateByProofId((prev) => ({
          ...prev,
          [expandedProofId]: {
            loading: false,
            loaded: true,
            dependsOn: response.depends_on || [],
            dependedOnBy: response.depended_on_by || [],
            mathlibDependedOnBy: response.mathlib_depended_on_by || [],
          },
        }));
      })
      .catch(() => {
        if (cancelled) {
          return;
        }
        setDependencyStateByProofId((prev) => ({
          ...prev,
          [expandedProofId]: {
            loading: false,
            loaded: true,
            dependsOn: [],
            dependedOnBy: [],
            mathlibDependedOnBy: [],
          },
        }));
      });

    return () => {
      cancelled = true;
    };
  }, [api, expandedDependencyState, expandedProofId, proofScope, proofStatus?.lean4_enabled]);

  useEffect(() => {
    if (!latestDependencyEvent || viewMode !== 'graph' || !proofGraphState.loaded) {
      return;
    }
    if ((proofScope === 'manual') !== isManualProofEvent(latestDependencyEvent)) {
      return;
    }
    if (appliedDependencyEventRef.current === latestDependencyEvent) {
      // A refetch this event caused reloads the graph with it; never apply it twice.
      return;
    }
    let disposed = false;
    const event = latestDependencyEvent;
    const getActiveSessionId = typeof api.getCurrentSession === 'function'
      ? async () => {
          const session = await api.getCurrentSession();
          return session?.is_active && session?.session_id ? String(session.session_id) : '';
        }
      : null;
    // Proof IDs restart per session: another session's edges never join this graph.
    proofEventIsForThisStore(event, { sessionId: boundSessionId, proofScope, getActiveSessionId })
      .then((relevant) => {
        if (!relevant || disposed) return;
        appliedDependencyEventRef.current = event;
        applyDependencyEvent(event);
      });
    return () => {
      disposed = true;
    };
  }, [api, boundSessionId, latestDependencyEvent, proofGraphState.loaded, proofScope, viewMode]);

  function applyDependencyEvent(latestDependencyEvent) {
    setProofGraphState((previous) => {
      if (!previous.loaded) {
        return previous;
      }

      const nodeIds = new Set(previous.nodes.map((node) => node.proof_id));
      const dependencyPayload = latestDependencyEvent.dependencies || [];
      const needsRefetch = !nodeIds.has(latestDependencyEvent.proof_id) || dependencyPayload.some(
        (dependency) => dependency.kind === 'moto' && dependency.source_ref && !nodeIds.has(dependency.source_ref)
      );

      if (needsRefetch) {
        return createEmptyGraphState();
      }

      const edgesMoto = [...previous.edgesMoto];
      const edgesMathlib = [...previous.edgesMathlib];
      const motoKeys = new Set(edgesMoto.map((edge) => `${edge.from}->${edge.to}:${edge.name || ''}`));
      const mathlibKeys = new Set(edgesMathlib.map((edge) => `${edge.from}->${edge.name}:${edge.source_ref || ''}`));

      dependencyPayload.forEach((dependency) => {
        if (dependency.kind === 'moto' && dependency.source_ref) {
          const key = `${latestDependencyEvent.proof_id}->${dependency.source_ref}:${dependency.name || ''}`;
          if (!motoKeys.has(key)) {
            motoKeys.add(key);
            edgesMoto.push({
              from: latestDependencyEvent.proof_id,
              to: dependency.source_ref,
              name: dependency.name,
            });
          }
          return;
        }

        if (dependency.kind === 'mathlib') {
          const key = `${latestDependencyEvent.proof_id}->${dependency.name}:${dependency.source_ref || ''}`;
          if (!mathlibKeys.has(key)) {
            mathlibKeys.add(key);
            edgesMathlib.push({
              from: latestDependencyEvent.proof_id,
              name: dependency.name,
              source_ref: dependency.source_ref,
            });
          }
        }
      });

      return {
        ...previous,
        edgesMoto,
        edgesMathlib,
      };
    });
  }

  useEffect(() => {
    // A graph load still in flight belongs to the previous store.
    graphRequestRef.current += 1;
    setProofGraphState(createEmptyGraphState());
  }, [api, boundSessionId, proofScope]);

  useEffect(() => {
    if (viewMode !== 'graph' || !proofStatus?.lean4_enabled) {
      return;
    }
    if (proofGraphState.loading || proofGraphState.loaded) {
      return;
    }

    // Marking the load as started re-runs this effect, so a cleanup flag would
    // drop the answer; only a newer request (or a store change) supersedes it.
    graphRequestRef.current += 1;
    const request = graphRequestRef.current;
    setProofGraphState((previous) => ({
      ...previous,
      loading: true,
      error: '',
    }));

    api.getProofGraph(proofScope)
      .then((response) => {
        if (graphRequestRef.current !== request) {
          return;
        }
        setProofGraphState({
          loading: false,
          loaded: true,
          error: '',
          nodes: response.nodes || [],
          edgesMoto: response.edges_moto || [],
          edgesMathlib: response.edges_mathlib || [],
        });
      })
      .catch((err) => {
        if (graphRequestRef.current !== request) {
          return;
        }
        setProofGraphState({
          loading: false,
          loaded: true,
          error: `Failed to load proof graph: ${err.message}`,
          nodes: [],
          edgesMoto: [],
          edgesMathlib: [],
        });
      });
  }, [api, proofGraphState.loaded, proofGraphState.loading, proofScope, proofStatus?.lean4_enabled, viewMode]);

  const availableBrainstorms = useMemo(
    () => (proofScope === 'manual'
      ? [{
          topic_id: MANUAL_AGGREGATOR_PROOF_SOURCE_ID,
          topic_prompt: 'Manual Aggregator database',
        }]
      : brainstorms),
    [brainstorms, proofScope]
  );

  const availablePapers = useMemo(
    () => (proofScope === 'manual'
      ? [{
          paper_id: MANUAL_COMPILER_CURRENT_PROOF_SOURCE_ID,
          title: 'Current Manual Compiler paper',
          status: 'current',
        }]
      : papers.filter((paper) => paper.status === 'complete')),
    [papers, proofScope]
  );

  const availableSources = useMemo(
    () => (manualSourceType === 'brainstorm' ? availableBrainstorms : availablePapers),
    [manualSourceType, availableBrainstorms, availablePapers]
  );

  useEffect(() => {
    if (availableSources.length === 0) {
      setManualSourceId('');
      return;
    }

    const sourceIdKey = manualSourceType === 'brainstorm' ? 'topic_id' : 'paper_id';
    const hasSelectedSource = availableSources.some((source) => source[sourceIdKey] === manualSourceId);
    if (!hasSelectedSource) {
      setManualSourceId(availableSources[0][sourceIdKey]);
    }
  }, [availableSources, manualSourceId, manualSourceType]);

  const counts = useMemo(() => {
    const novel = proofs.filter(isPromptNovelProof).length;
    const duplicateNovel = proofs.filter((proof) => proof.novelty_tier === 'duplicate_novel').length;
    const majorDiscovery = proofs.filter((proof) => proof.novelty_tier === 'major_mathematical_discovery').length;
    const discovery = proofs.filter((proof) => proof.novelty_tier === 'mathematical_discovery').length;
    const variant = proofs.filter((proof) => proof.novelty_tier === 'novel_variant').length;
    const formulation = proofs.filter((proof) => proof.novelty_tier === 'novel_formulation').length;
    const legacyNovel = novel - majorDiscovery - discovery - variant - formulation;
    return {
      total: proofs.length,
      novel,
      duplicateNovel,
      known: proofs.length - novel,
      majorDiscovery,
      discovery,
      variant,
      formulation,
      legacyNovel,
    };
  }, [proofs]);

  const translationDocuments = useMemo(
    () => proofs.map((proof) => ({
      docKey: getProofTranslationKey(proofScope, proof),
      kind: 'proof',
      title: proof.theorem_name || proof.proof_id,
      profile: 'fields',
      parts: getProofTranslationParts(proof),
    })),
    [proofs, proofScope]
  );
  const translation = useTranslatedDocuments(translationDocuments);
  // Translated prose when this proof's translation is ready; otherwise the original.
  const getDisplayedProofText = (proof, field) => {
    const translated = translation.byKey[getProofTranslationKey(proofScope, proof)]?.parts?.[field];
    return typeof translated === 'string' ? translated : proof[field];
  };

  const visibleProofs = useMemo(() => {
    if (filter === 'novel') {
      return proofs.filter(isPromptNovelProof);
    }
    if (filter === 'duplicate_novel') {
      return proofs.filter((proof) => proof.novelty_tier === 'duplicate_novel');
    }
    if (filter === 'major_mathematical_discovery') {
      return proofs.filter((proof) => proof.novelty_tier === 'major_mathematical_discovery');
    }
    if (filter === 'mathematical_discovery') {
      return proofs.filter((proof) => proof.novelty_tier === 'mathematical_discovery');
    }
    if (filter === 'novel_variant') {
      return proofs.filter((proof) => proof.novelty_tier === 'novel_variant');
    }
    if (filter === 'novel_formulation') {
      return proofs.filter((proof) => proof.novelty_tier === 'novel_formulation');
    }
    return proofs;
  }, [proofs, filter]);
  const visibleProofIds = useMemo(
    () => visibleProofs.map((proof) => proof.proof_id),
    [visibleProofs]
  );
  const selectableVisibleProofs = useMemo(
    () => visibleProofs.filter((proof) => {
      const liveContext = classifyProofLiveContext(proof);
      return liveContext.canPrune || liveContext.canUndo;
    }),
    [visibleProofs]
  );
  const selectedProofs = useMemo(
    () => proofs.filter((proof) => selectedProofIds.has(proof.proof_id)),
    [proofs, selectedProofIds]
  );
  const selectedPrunableProofs = useMemo(
    () => selectedProofs.filter((proof) => classifyProofLiveContext(proof).canPrune),
    [selectedProofs]
  );
  const selectedRestorableProofs = useMemo(
    () => selectedProofs.filter((proof) => classifyProofLiveContext(proof).canUndo),
    [selectedProofs]
  );
  const allVisibleEligibleSelected = selectableVisibleProofs.length > 0
    && selectableVisibleProofs.every((proof) => selectedProofIds.has(proof.proof_id));
  const showManualPanel = Boolean(proofStatus?.lean4_path);
  const effectiveProofStatus = sharedProofStatus || proofStatus;
  // Checks on an earlier session's items name that session in their source ID.
  const checkSourceId = manualSourceId && boundSessionId
    ? `${boundSessionId}:${manualSourceId}`
    : manualSourceId;
  const sourceRunState = checkSourceId
    ? getSourceState(manualSourceType, checkSourceId, proofScope)
    : null;
  const manualChecksDisabled = (
    !manualCheckEnabled ||
    isProofRunBusy(sourceRunState) ||
    availableSources.length === 0
  );
  const manualCheckButtonTitle = !effectiveProofStatus
    ? 'Loading proof runtime status...'
    : !effectiveProofStatus?.lean4_enabled
      ? 'Lean 4 proof checks are disabled.'
    : isProofRunBusy(sourceRunState)
      ? 'A proof run is already active for this source.'
    : !manualCheckEnabled
      ? (manualCheckReason || 'Manual proof checks are not ready yet.')
      : availableSources.length === 0
        ? (manualSourceType === 'brainstorm' ? 'No brainstorms are available yet.' : 'No completed papers are available yet.')
        : manualCheckReason;

  const handleSelectGraphProof = (proofId) => {
    setExpandedProofId(proofId);
    setViewMode('list');
  };

  const handleRunProofCheck = async (runMode, runOptions = {}) => {
    if (!manualSourceId) {
      return;
    }

    try {
      setManualCheckPending(true);
      setManualCheckMessage('');
      await queueManualProofCheck({
        sourceType: manualSourceType,
        sourceId: checkSourceId,
        scope: proofScope,
        runMode,
        ...runOptions,
      });
      setManualCheckMessage(
        `Queued ${runMode === 'loop_with_pruning' ? 'continuous' : 'one-round'} proof check for ${manualSourceType} ${checkSourceId}.`
      );
      setShowProofCheckMode(false);
    } catch (err) {
      setManualCheckMessage(`Failed to queue proof check: ${err.message}`);
    } finally {
      setManualCheckPending(false);
    }
  };

  const handleDownloadLeanProof = async (proof) => {
    try {
      const leanCode = await api.getProofLeanSource(proof.proof_id, proofScope);
      if (!leanCode) {
        throw new Error('Lean source is unavailable for this proof.');
      }
      downloadTextFile(leanCode, `${proof.proof_id}.lean`, 'text/plain');
    } catch (err) {
      setError(`Failed to download Lean proof: ${err.message}`);
    }
  };

  const handleDownloadCertificate = async (proof) => {
    try {
      const certificate = await api.getProofCertificate(proof.proof_id, proofScope);
      downloadTextFile(
        JSON.stringify(certificate, null, 2),
        `${proof.proof_id}_certificate.json`,
        'application/json'
      );
    } catch (err) {
      setError(`Failed to download proof certificate: ${err.message}`);
    }
  };

  const handleDownloadNoveltyGroup = async (proof) => {
    try {
      const anchorId = getNoveltyGroupAnchorIds(proof)[0] || proof.proof_id;
      const group = await api.getProofNoveltyGroup(anchorId, proofScope);
      downloadTextFile(
        JSON.stringify(group, null, 2),
        `${proof.proof_id}_novelty_group.json`,
        'application/json'
      );
    } catch (err) {
      setError(`Failed to download novelty-ranked proof group: ${err.message}`);
    }
  };

  const refreshLiveContextSurfaces = async () => {
    await loadProofs();
    setProofGraphState(createEmptyGraphState());
    const refreshers = [
      api.refreshProofGraph,
      api.refreshLatestAssistantPack,
    ].filter((callback) => typeof callback === 'function');
    await Promise.allSettled(refreshers.map((callback) => callback()));
  };

  useEffect(() => {
    const selectableIds = new Set(
      proofs
        .filter((proof) => {
          const liveContext = classifyProofLiveContext(proof);
          return liveContext.canPrune || liveContext.canUndo;
        })
        .map((proof) => proof.proof_id)
    );
    setSelectedProofIds((current) => {
      const next = new Set([...current].filter((proofId) => selectableIds.has(proofId)));
      if (next.size === current.size && [...next].every((proofId) => current.has(proofId))) {
        return current;
      }
      return next;
    });
  }, [proofs]);

  const toggleProofSelection = (proofId) => {
    setSelectedProofIds((current) => {
      const next = new Set(current);
      if (next.has(proofId)) next.delete(proofId);
      else next.add(proofId);
      return next;
    });
  };

  const toggleSelectAllVisible = () => {
    setSelectedProofIds((current) => {
      const next = new Set(current);
      if (allVisibleEligibleSelected) {
        selectableVisibleProofs.forEach((proof) => next.delete(proof.proof_id));
      } else {
        selectableVisibleProofs.forEach((proof) => next.add(proof.proof_id));
      }
      return next;
    });
  };

  const openBulkLiveContextConfirm = (status) => {
    const eligibleProofs = status === 'pruned' ? selectedPrunableProofs : selectedRestorableProofs;
    if (eligibleProofs.length === 0) {
      setLiveContextMessage(
        status === 'pruned'
          ? 'None of the selected proofs are active and eligible for user pruning.'
          : 'None of the selected proofs are user-pruned and eligible for restore.'
      );
      return;
    }
    setLiveContextMessage('');
    setBulkLiveContextConfirm({
      status,
      proofSetRevision,
      proofScope,
      sessionId: boundSessionId,
      items: eligibleProofs.map((proof) => {
        const payload = buildProofLiveContextMutation(proof, {
          status,
          reason: status === 'active'
            ? 'User restored this occurrence to the owning run live context.'
            : '',
          proofSetRevision,
        });
        return {
          proofId: proof.proof_id,
          status: payload.status,
          runId: payload.expected_run_id,
          reason: payload.reason,
          theoremHash: payload.expected_theorem_hash,
          leanHash: payload.expected_lean_hash,
        };
      }),
      reason: '',
    });
  };

  const handleBulkLiveContextMutation = async () => {
    const status = bulkLiveContextConfirm?.status;
    const items = bulkLiveContextConfirm?.items || [];
    if (!status || items.length === 0) {
      setBulkLiveContextConfirm(null);
      setLiveContextMessage('No eligible proofs remain in this batch. Refresh and select proofs again.');
      return;
    }
    if (
      bulkLiveContextConfirm.proofScope !== proofScope
      || bulkLiveContextConfirm.sessionId !== boundSessionId
      || bulkLiveContextConfirm.proofSetRevision !== proofSetRevision
    ) {
      setBulkLiveContextConfirm(null);
      setSelectedProofIds(new Set());
      setLiveContextMessage('The proof set changed while confirmation was open. Review the refreshed list and select again.');
      return;
    }
    if (typeof api.updateProofLiveContextBulk !== 'function') {
      setLiveContextMessage('Bulk live-context mutation is unavailable in this frontend/API build.');
      return;
    }

    try {
      setBulkLiveContextPending(true);
      setLiveContextMessage('');
      const reason = String(bulkLiveContextConfirm.reason || '').trim();
      const confirmedItems = items.map((item) => ({
        ...item,
        reason: status === 'pruned' ? reason : item.reason,
      }));
      const response = await api.updateProofLiveContextBulk({
        scope: bulkLiveContextConfirm.proofScope,
        proofSetRevision: bulkLiveContextConfirm.proofSetRevision,
        items: confirmedItems,
      });
      if (Number.isInteger(response?.proof_set_revision)) {
        setProofSetRevision(response.proof_set_revision);
      }
      setBulkLiveContextConfirm(null);
      setSelectedProofIds(new Set());
      setLiveContextMessage(
        `${confirmedItems.length} proof${confirmedItems.length === 1 ? '' : 's'} ${
          status === 'pruned' ? 'pruned from' : 'restored to'
        } this run’s live model context.`
      );
      await refreshLiveContextSurfaces();
    } catch (err) {
      const stale = err?.status === 409 || /revision|stale|changed|conflict/i.test(err?.message || '');
      setBulkLiveContextConfirm(null);
      setSelectedProofIds(new Set());
      setLiveContextMessage(
        stale
          ? 'The proof set changed before the batch completed. Selection was cleared and current state is being refreshed.'
          : `Bulk live-context update failed: ${err.message || 'Unknown error'}`
      );
      if (stale) await refreshLiveContextSurfaces();
    } finally {
      setBulkLiveContextPending(false);
    }
  };

  const handleLiveContextMutation = async (proof, status) => {
    const reason = status === 'pruned'
      ? String(liveContextConfirm?.reason || '').trim()
      : 'User restored this occurrence to the owning run live context.';
    if (typeof api.updateProofLiveContext !== 'function') {
      setLiveContextMessage('Live-context mutation is unavailable in this frontend/API build.');
      return;
    }
    try {
      setLiveContextPendingId(proof.proof_id);
      setLiveContextMessage('');
      const payload = buildProofLiveContextMutation(proof, {
        status,
        reason,
        proofSetRevision,
      });
      const response = await api.updateProofLiveContext({
        proofId: proof.proof_id,
        scope: proofScope,
        status: payload.status,
        runId: payload.expected_run_id,
        proofSetRevision: payload.expected_proof_set_revision,
        reason: payload.reason,
        theoremHash: payload.expected_theorem_hash,
        leanHash: payload.expected_lean_hash,
      });
      if (Number.isInteger(response?.proof_set_revision)) {
        setProofSetRevision(response.proof_set_revision);
      }
      setLiveContextConfirm(null);
      setLiveContextMessage(
        status === 'pruned'
          ? 'Proof pruned from this run’s live model context. The verified record and downloads remain intact.'
          : 'Proof restored to this run’s live model context.'
      );
      await refreshLiveContextSurfaces();
    } catch (err) {
      const stale = err?.status === 409 || /revision|stale|changed|conflict/i.test(err?.message || '');
      setLiveContextMessage(
        stale
          ? 'The proof set changed before this action completed. Refreshing current state; review the proof and try again.'
          : `Live-context update failed: ${err.message || 'Unknown error'}`
      );
      if (stale) await refreshLiveContextSurfaces();
    } finally {
      setLiveContextPendingId(null);
    }
  };

  return (
    <div className="math-proofs-view">
      <div className="math-proofs-header">
        <div>
          <h2>{title}</h2>
          <p>{description}</p>
        </div>

        <div className="math-proofs-status-group">
          <span className={`math-proofs-status ${proofStatus?.workspace_ready ? 'ready' : 'pending'} ${proofStatus && !proofStatus.lean4_enabled ? 'disabled' : ''}`}>
            {getLeanStatusLabel(proofStatus)}
          </span>
          <span className="math-proofs-count">
            {counts.novel || 0} novel / {counts.total || 0} total
          </span>
          <button className="math-proofs-refresh" onClick={loadProofs}>
            Refresh
          </button>
        </div>
      </div>

      <div className="math-proofs-toolbar">
        <div className="math-proofs-toolbar-groups">
          <div className="math-proofs-filters">
            <button
              className={`math-proofs-filter ${filter === 'novel' ? 'active' : ''}`}
              onClick={() => setFilter('novel')}
            >
              All Novel ({counts.novel || 0})
            </button>
            <button
              className={`math-proofs-filter math-proofs-filter--platinum ${filter === 'major_mathematical_discovery' ? 'active' : ''}`}
              onClick={() => setFilter('major_mathematical_discovery')}
            >
              Major Discovery ({counts.majorDiscovery || 0})
            </button>
            <button
              className={`math-proofs-filter math-proofs-filter--gold ${filter === 'mathematical_discovery' ? 'active' : ''}`}
              onClick={() => setFilter('mathematical_discovery')}
            >
              Minor Mathematical Discovery ({counts.discovery || 0})
            </button>
            <button
              className={`math-proofs-filter math-proofs-filter--silver ${filter === 'novel_variant' ? 'active' : ''}`}
              onClick={() => setFilter('novel_variant')}
            >
              Reformulation ({counts.variant || 0})
            </button>
            <button
              className={`math-proofs-filter math-proofs-filter--bronze ${filter === 'novel_formulation' ? 'active' : ''}`}
              onClick={() => setFilter('novel_formulation')}
            >
              Formalization ({counts.formulation || 0})
            </button>
            <button
              className={`math-proofs-filter math-proofs-filter--duplicate-novel ${filter === 'duplicate_novel' ? 'active' : ''}`}
              onClick={() => setFilter('duplicate_novel')}
            >
              Duplicate Novel ({counts.duplicateNovel || 0})
            </button>
            <button
              className={`math-proofs-filter ${filter === 'all' ? 'active' : ''}`}
              onClick={() => setFilter('all')}
            >
              All Verified ({counts.total || 0})
            </button>
          </div>

          <div className="math-proofs-filters">
            <button
              className={`math-proofs-filter ${viewMode === 'list' ? 'active' : ''}`}
              onClick={() => setViewMode('list')}
            >
              List
            </button>
            <button
              className={`math-proofs-filter ${viewMode === 'graph' ? 'active' : ''}`}
              onClick={() => setViewMode('graph')}
              disabled={!proofStatus?.lean4_enabled}
              title={!proofStatus?.lean4_enabled ? 'Graph view requires Lean 4 proof data.' : undefined}
            >
              Graph
            </button>
          </div>
        </div>

        <div className="math-proofs-version-group">
          <div className="math-proofs-version">
            {proofStatus?.lean4_version || 'Lean 4 version unavailable'}
          </div>
          {proofStatus?.lsp_available && (
            <div className="math-proofs-version">
              {proofStatus.lsp_active ? 'Persistent LSP Active' : 'Persistent LSP Ready'}
            </div>
          )}
          {proofStatus?.smt_enabled && (
            <div className="math-proofs-version">
              {proofStatus.smt_available ? 'Z3 Ready' : 'Z3 Unavailable'}
            </div>
          )}
        </div>
      </div>

      {showManualPanel && (
        <div className="math-proofs-manual-panel">
          <div className="math-proofs-manual-copy">
            <strong>Manual proof check</strong>
            <span>
              {proofScope === 'manual'
                ? 'Queue a Lean 4 proof pass for the manual Aggregator database or current Compiler paper.'
                : 'Queue a Lean 4 proof pass for any brainstorm or completed paper.'}
            </span>
          </div>
          <div className="math-proofs-manual-controls">
            <select
              value={manualSourceType}
              onChange={(event) => setManualSourceType(event.target.value)}
              disabled={manualCheckPending}
            >
              <option value="brainstorm">Brainstorm</option>
              <option value="paper">Paper</option>
            </select>
            <select
              value={manualSourceId}
              onChange={(event) => setManualSourceId(event.target.value)}
              disabled={manualCheckPending || availableSources.length === 0}
            >
              {availableSources.length === 0 && (
                <option value="">
                  {manualSourceType === 'brainstorm' ? 'No brainstorms available' : 'No completed papers available'}
                </option>
              )}
              {manualSourceType === 'brainstorm' &&
                availableBrainstorms.map((brainstorm) => (
                  <option key={brainstorm.topic_id} value={brainstorm.topic_id}>
                    {brainstorm.topic_id} - {truncate(brainstorm.topic_prompt, 80)}
                  </option>
                ))}
              {manualSourceType === 'paper' &&
                availablePapers.map((paper) => (
                  <option key={paper.paper_id} value={paper.paper_id}>
                    {paper.paper_id} - {truncate(paper.title, 80)}
                  </option>
                ))}
            </select>
            <button
              className="math-proofs-run-check"
              onClick={() => setShowProofCheckMode(true)}
              disabled={manualChecksDisabled || manualCheckPending}
              title={manualCheckButtonTitle || undefined}
            >
              {manualCheckPending ? 'Queueing...' : 'Search For More Mathematical Proofs'}
            </button>
          </div>
        </div>
      )}
      <ProofRunStatusControls
        run={sourceRunState}
        sourceLabel={checkSourceId ? `${manualSourceType} ${checkSourceId}` : ''}
        onStop={stopProofRun}
      />
      {showProofCheckMode && (
        <ProofCheckModeModal
          sourceTitle={`${manualSourceType} ${checkSourceId}`}
          sourceType={manualSourceType}
          sourceId={checkSourceId}
          busy={manualCheckPending}
          error={manualCheckMessage.startsWith('Failed') ? manualCheckMessage : ''}
          onClose={() => setShowProofCheckMode(false)}
          onConfirm={handleRunProofCheck}
        />
      )}

      {viewMode === 'list' && visibleProofs.length > 0 && (
        <div className="proof-bulk-toolbar" aria-label="Bulk live-context actions">
          <label className="proof-bulk-select-all">
            <input
              type="checkbox"
              checked={allVisibleEligibleSelected}
              onChange={toggleSelectAllVisible}
              disabled={selectableVisibleProofs.length === 0 || bulkLiveContextPending}
            />
            <span>Select all visible eligible ({selectableVisibleProofs.length})</span>
          </label>
          <span className="proof-bulk-selection-count">
            {selectedProofIds.size} selected
            {selectedProofIds.size > 0 && (
              <> · {selectedPrunableProofs.length} prunable · {selectedRestorableProofs.length} restorable</>
            )}
          </span>
          <div className="proof-bulk-actions">
            <button
              type="button"
              onClick={() => openBulkLiveContextConfirm('pruned')}
              disabled={selectedProofIds.size === 0 || bulkLiveContextPending}
            >
              Bulk prune
            </button>
            <button
              type="button"
              className="restore"
              onClick={() => openBulkLiveContextConfirm('active')}
              disabled={selectedProofIds.size === 0 || bulkLiveContextPending}
            >
              Bulk restore
            </button>
            <button
              type="button"
              className="clear"
              onClick={() => setSelectedProofIds(new Set())}
              disabled={selectedProofIds.size === 0 || bulkLiveContextPending}
            >
              Clear selection
            </button>
          </div>
        </div>
      )}

      {bulkLiveContextConfirm && (
        <div className="proof-live-context-confirm proof-bulk-confirm" role="dialog" aria-modal="true" aria-label="Confirm bulk live-context update">
          <strong>
            {bulkLiveContextConfirm.status === 'pruned' ? 'Prune' : 'Restore'}{' '}
            {bulkLiveContextConfirm.items.length} selected proof
            {bulkLiveContextConfirm.items.length === 1 ? '' : 's'}?
          </strong>
          <span>
            Only proofs eligible for this action are included. The other selected proofs are unchanged.
            Verified records, history, certificates, Lean source, and future-run retrieval remain available.
          </span>
          {bulkLiveContextConfirm.status === 'pruned' && (
            <label>
              Reason (optional, shared by this batch)
              <textarea
                value={bulkLiveContextConfirm.reason}
                onChange={(event) => setBulkLiveContextConfirm((current) => ({
                  ...current,
                  reason: event.target.value,
                }))}
                placeholder="Why should these occurrences leave the current run context?"
              />
            </label>
          )}
          <div className="proof-live-context-confirm-actions">
            <button type="button" onClick={handleBulkLiveContextMutation} disabled={bulkLiveContextPending}>
              {bulkLiveContextPending
                ? 'Updating…'
                : `Confirm ${bulkLiveContextConfirm.status === 'pruned' ? 'prune' : 'restore'}`}
            </button>
            <button type="button" onClick={() => setBulkLiveContextConfirm(null)} disabled={bulkLiveContextPending}>
              Cancel
            </button>
          </div>
        </div>
      )}

      {manualCheckMessage && (
        <div className={`math-proofs-banner ${manualCheckMessage.startsWith('Failed') ? 'error' : 'success'}`}>
          {manualCheckMessage}
        </div>
      )}
      {liveContextMessage && (
        <div className={`math-proofs-banner ${/failed|unavailable|changed/i.test(liveContextMessage) ? 'error' : 'success'}`}>
          {liveContextMessage}
        </div>
      )}

      {loading && <div className="math-proofs-empty">Loading proof database...</div>}
      {!loading && error && <div className="math-proofs-error">{error}</div>}

      {!loading && !error && visibleProofs.length === 0 && (
        <div className="math-proofs-empty">
          {proofScope === 'manual'
            ? 'No manual proofs verified yet. Use Search For More Mathematical Proofs or run a manual proof check here.'
            : 'No proofs verified yet. Proofs are automatically checked at brainstorm and paper completion.'}
        </div>
      )}

      {!loading && !error && visibleProofs.length > 0 && viewMode === 'graph' && (
        <>
          {proofStatus && !proofStatus.lean4_enabled && (
            <div className="math-proofs-empty">
              Graph view is unavailable while Lean 4 proof support is disabled.
            </div>
          )}
          {!proofStatus && (
            <div className="math-proofs-empty">Loading proof runtime status…</div>
          )}
          {proofStatus?.lean4_enabled && proofGraphState.loading && (
            <div className="math-proofs-empty">Loading proof dependency graph...</div>
          )}
          {proofStatus?.lean4_enabled && !proofGraphState.loading && proofGraphState.error && (
            <div className="math-proofs-error">{proofGraphState.error}</div>
          )}
          {proofStatus?.lean4_enabled && !proofGraphState.loading && !proofGraphState.error && (
            <ProofGraph
              nodes={proofGraphState.nodes}
              edgesMoto={proofGraphState.edgesMoto}
              edgesMathlib={proofGraphState.edgesMathlib}
              visibleProofIds={visibleProofIds}
              expandedProofId={expandedProofId}
              onSelectProof={handleSelectGraphProof}
            />
          )}
        </>
      )}

      {!loading && !error && visibleProofs.length > 0 && viewMode === 'list' && (
        <div className="math-proofs-list">
          {visibleProofs.map((proof) => {
            const isExpanded = expandedProofId === proof.proof_id;
            const dependencyState = dependencyStateByProofId[proof.proof_id];
            const dependsOn = dependencyState?.dependsOn || [];
            const dependedOnBy = dependencyState?.dependedOnBy || [];
            const mathlibDependedOnBy = dependencyState?.mathlibDependedOnBy || [];
            const showDependencyDetails = Boolean(
              proofStatus?.lean4_enabled &&
              (dependencyState?.loading || dependsOn.length > 0 || dependedOnBy.length > 0 || mathlibDependedOnBy.length > 0)
            );
            const liveContext = classifyProofLiveContext(proof);
            const riskWarnings = getProofLiveContextRiskWarnings(proof, dependencyState);
            const isMutationPending = liveContextPendingId === proof.proof_id;
            const isConfirming = liveContextConfirm?.proofId === proof.proof_id;
            const theoremStatement = getDisplayedProofText(proof, 'theorem_statement');
            const formalSketch = getDisplayedProofText(proof, 'formal_sketch');
            const noveltyReasoning = getDisplayedProofText(proof, 'novelty_reasoning');
            const noveltyGroupClaim = getDisplayedProofText(proof, 'novelty_group_claim');
            // Each proof has its own language choice; the default comes from the translation window.
            const proofTranslation = translation.forKey(getProofTranslationKey(proofScope, proof));
            return (
              <article
                key={proof.proof_id}
                className={`math-proof-card ${getTierBadge(proof).cardClass} ${liveContext.isPruned && !isExpanded ? 'live-context-pruned-collapsed' : ''} ${liveContext.isPruned && isExpanded ? 'live-context-pruned-expanded' : ''}`}
              >
                <div className="math-proof-card-header">
                  {(liveContext.canPrune || liveContext.canUndo) && (
                    <label
                      className="math-proof-select"
                      onClick={(event) => event.stopPropagation()}
                    >
                      <input
                        type="checkbox"
                        checked={selectedProofIds.has(proof.proof_id)}
                        onChange={() => toggleProofSelection(proof.proof_id)}
                        disabled={bulkLiveContextPending}
                        aria-label={`Select proof ${proof.theorem_name || theoremStatement} (${proof.proof_id})`}
                      />
                    </label>
                  )}
                  <div>
                    <div className="math-proof-card-topline">
                      <span className={`math-proof-badge ${getTierBadge(proof).badgeClass}`}>
                        {getTierBadge(proof).label}
                      </span>
                      {isMasterProof(proof) && (
                        <span className="math-proof-badge master-proof">{formatMasterProofBadge(proof)}</span>
                      )}
                      <ProofHypothesisBadge
                        proof={proof}
                        className="math-proof-badge"
                        reason={getDisplayedProofText(proof, 'hypothesis_status_reason')}
                      />
                      <span className="math-proof-source">
                        {proof.source_type} {proof.source_id}
                      </span>
                      {liveContext.isPruned && (
                        <span className={`proof-live-context-badge ${liveContext.badgeClass}`}>
                          {liveContext.badgeLabel}
                        </span>
                      )}
                    </div>
                    <h3>{theoremStatement}</h3>
                    <p className="math-proof-summary">
                      {truncate(noveltyReasoning || formalSketch || 'Lean 4 verified this proof.')}
                    </p>
                  </div>

                  <div className="math-proof-card-actions">
                    <TranslationLanguageSwitch translation={proofTranslation} className="math-proof-language" />
                    <button
                      type="button"
                      className="math-proof-download math-proof-download--compact"
                      onClick={() => handleDownloadLeanProof(proof)}
                    >
                      Download .lean
                    </button>
                    <button
                      type="button"
                      className="math-proof-expand"
                      onClick={() => setExpandedProofId(isExpanded ? null : proof.proof_id)}
                      aria-expanded={isExpanded}
                      aria-controls={`proof-details-${boundSessionId || 'current'}-${proof.proof_id}`}
                    >
                      {isExpanded ? 'Hide Details' : 'View Details'}
                    </button>
                  </div>
                </div>

                <div className="math-proof-meta">
                  <span>Solver: {proof.solver || 'Lean 4'}</span>
                  <span>Attempts: {proof.attempt_count || proof.attempts?.length || 0}</span>
                  <span>Created: {formatDate(proof.created_at)}</span>
                  {liveContext.isPruned && <span>Owning run: {liveContext.ownerRunId || 'Unknown'}</span>}
                  {liveContext.isPruned && <span>Pruned by: {liveContext.actorLabel}</span>}
                </div>
                {isExpanded && <TranslationPendingNotice translation={proofTranslation} />}

                {liveContext.isPruned && (
                  <div className="proof-live-context-note">
                    <strong>Excluded only from the owning run’s live model context.</strong>
                    <span>{liveContext.reason || 'No prune reason was recorded.'}</span>
                  </div>
                )}

                {isConfirming && (
                  <div className="proof-live-context-confirm" role="group" aria-label="Confirm live-context prune">
                    <strong>Prune this proof from the owning run’s live model context?</strong>
                    <span>The verified record, history, certificate, Lean source, and future-run retrieval remain available.</span>
                    {riskWarnings.map((warning) => (
                      <span key={warning} className="proof-live-context-warning">Warning: {warning}</span>
                    ))}
                    <label>
                      Reason (optional)
                      <textarea
                        value={liveContextConfirm.reason}
                        onChange={(event) => setLiveContextConfirm((current) => ({
                          ...current,
                          reason: event.target.value,
                        }))}
                        placeholder="Why should this occurrence leave the current run context?"
                      />
                    </label>
                    <div className="proof-live-context-confirm-actions">
                      <button
                        type="button"
                        onClick={() => handleLiveContextMutation(proof, 'pruned')}
                        disabled={isMutationPending}
                      >
                        {isMutationPending ? 'Pruning…' : 'Confirm prune'}
                      </button>
                      <button type="button" onClick={() => setLiveContextConfirm(null)} disabled={isMutationPending}>
                        Cancel
                      </button>
                    </div>
                  </div>
                )}

                {isExpanded && (
                  <div
                    id={`proof-details-${boundSessionId || 'current'}-${proof.proof_id}`}
                    className="math-proof-details"
                    role="region"
                    aria-label={`Details for ${proof.theorem_name || theoremStatement}`}
                  >
                    <div className="math-proof-actions">
                      <button
                        type="button"
                        className="math-proof-download"
                        onClick={() => handleDownloadCertificate(proof)}
                      >
                        Download Certificate (JSON)
                      </button>
                      <button
                        type="button"
                        className="math-proof-download"
                        onClick={() => handleDownloadLeanProof(proof)}
                      >
                        Download .lean
                      </button>
                      {getNoveltyGroupAnchorIds(proof).length > 0 && (
                        <button
                          type="button"
                          className="math-proof-download"
                          onClick={() => handleDownloadNoveltyGroup(proof)}
                        >
                          Download Ranked Group (JSON)
                        </button>
                      )}
                      {liveContext.canPrune && (
                        <button
                          type="button"
                          className="math-proof-live-context-action"
                          onClick={() => setLiveContextConfirm({
                            proofId: proof.proof_id,
                            reason: '',
                          })}
                          disabled={isMutationPending}
                        >
                          Prune from live context
                        </button>
                      )}
                      {liveContext.canUndo && (
                        <button
                          type="button"
                          className="math-proof-live-context-action restore"
                          onClick={() => handleLiveContextMutation(proof, 'active')}
                          disabled={isMutationPending}
                        >
                          {isMutationPending ? 'Restoring…' : 'Undo user prune'}
                        </button>
                      )}
                    </div>

                    <MasterProofDetails
                      proof={proof}
                      loadBundle={(target) => api.getMasterProofBundle(target.proof_id, proofScope)}
                    />

                    {proof.theorem_name && (
                      <div className="math-proof-detail-block">
                        <strong>Theorem Name</strong>
                        <div>{proof.theorem_name}</div>
                      </div>
                    )}

                    {proof.source_title && (
                      <div className="math-proof-detail-block">
                        <strong>Source Title</strong>
                        <div>{proof.source_title}</div>
                      </div>
                    )}

                    {formalSketch && (
                      <div className="math-proof-detail-block">
                        <strong>Formal Sketch</strong>
                        <div>{formalSketch}</div>
                      </div>
                    )}

                    {noveltyReasoning && (
                      <div className="math-proof-detail-block">
                        <strong>Novelty Review</strong>
                        <div>{noveltyReasoning}</div>
                      </div>
                    )}
                    <ProofHypothesisDetail
                      proof={proof}
                      reason={getDisplayedProofText(proof, 'hypothesis_status_reason')}
                    />

                    <div className="math-proof-detail-block">
                      <strong>Discovery Ranking Scope</strong>
                      <div>
                        {proof.novelty_scope === 'group'
                          ? `Verified proof group (${getNoveltyGroupSize(proof)} proofs including this proof)`
                          : 'Accepted Lean statement alone'}
                      </div>
                      {noveltyGroupClaim && <div>{noveltyGroupClaim}</div>}
                      {proof.novelty_scope === 'group' && proof.novelty_group_proof_ids?.length > 0 && (
                        <div>Ranked with: {proof.novelty_group_proof_ids.join(', ')}</div>
                      )}
                    </div>

                    {proof.solver_hints?.length > 0 && (
                      <div className="math-proof-detail-block">
                        <strong>Solver Hints Used</strong>
                        <div>{proof.solver_hints.join(', ')}</div>
                      </div>
                    )}

                    {showDependencyDetails && (
                      <div className="math-proof-detail-block">
                        <strong>Proof Dependencies</strong>
                        {dependencyState?.loading ? (
                          <div className="math-proof-dependency-empty">Loading dependency graph...</div>
                        ) : (
                          <div className="math-proof-dependency-groups">
                            {dependsOn.length > 0 && (
                              <div>
                                <div className="math-proof-dependency-heading">Depends on</div>
                                <ul className="math-proof-dependency-list">
                                  {dependsOn.map((dependency, index) => (
                                    <li key={`${dependency.kind}-${dependency.name}-${index}`}>
                                      <span className="math-proof-dependency-kind">{dependency.kind}</span>
                                      <span>{dependency.name}</span>
                                      {dependency.source_ref && (
                                        <span className="math-proof-dependency-source">{dependency.source_ref}</span>
                                      )}
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}

                            {dependedOnBy.length > 0 && (
                              <div>
                                <div className="math-proof-dependency-heading">Depended on by</div>
                                <ul className="math-proof-dependency-list">
                                  {dependedOnBy.map((dependency) => (
                                    <li key={dependency.proof_id}>
                                      <span>{dependency.theorem_name || dependency.proof_id}</span>
                                      <span className="math-proof-dependency-source">
                                        {truncate(dependency.theorem_statement, 120)}
                                      </span>
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}

                            {mathlibDependedOnBy.length > 0 && (
                              <div>
                                <div className="math-proof-dependency-heading">Shared Mathlib Usage</div>
                                <ul className="math-proof-dependency-list">
                                  {mathlibDependedOnBy.map((entry) => (
                                    <li key={entry.name}>
                                      <span className="math-proof-dependency-kind">mathlib</span>
                                      <span>{entry.name}</span>
                                      <span className="math-proof-dependency-source">
                                        {entry.dependents?.length || 0} proof(s) also use this lemma
                                      </span>
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    <div className="math-proof-detail-block">
                      <strong>Lean 4 Code</strong>
                      <pre className="math-proof-code">{proof.lean_code}</pre>
                    </div>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}

export default MathematicalProofs;
