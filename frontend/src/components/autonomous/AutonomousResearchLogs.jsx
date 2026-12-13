/**
 * AutonomousResearchLogs - Metrics and event log for autonomous research.
 * Shows submission accept/reject statistics broken down by each submitter role.
 * Includes API call logging with full request/response details.
 */
import React, { useRef, useEffect, useMemo, useState } from 'react';
import { autonomousAPI } from '../../services/api';
import ApiCallLogs from '../ApiCallLogs';
import ProofCompetitionBenchmarkReport from './ProofCompetitionBenchmarkReport';
import { getNoveltyGroupSize } from '../../utils/proofPresentation';
import { withProofModel } from '../../utils/activityNormalization';
import {
  formatEmptyProofDiscoveryMessage,
  formatHungConnectionMessage,
  formatProofRunEventMessage,
  formatMasterProofMessage,
  formatProofAttemptStartedMessage,
  formatProofName,
  withRouteIdentity,
  masterProofCountNote,
  formatProofCheckCompleteText,
  isProofCheckErrorEvent,
  MODEL_OUTPUT_NORMALIZED_EVENT,
  formatModelOutputNormalizedMessage,
  MODEL_OUTPUT_CONTRACT_FAILED_EVENT,
  VALIDATOR_OUTPUT_CONTRACT_FAILED_EVENT,
  VALIDATOR_BATCH_INTERRUPTED_EVENT,
  formatModelOutputContractFailedMessage,
  formatValidatorBatchInterruptedMessage,
  formatProofFramingDecidedMessage,
} from '../../utils/activityStyles';
import { DEFAULT_EMPTY_PROOF_FEEDBACK, formatProofLeanResponse } from '../../utils/proofLeanResponse';
import './AutonomousResearch.css';

const AutonomousResearchLogs = ({ stats, events }) => {
  const eventsContainerRef = useRef(null);
  const prevEventsLengthRef = useRef(0);
  const [expandedSubmitters, setExpandedSubmitters] = useState({});

  // Auto-scroll event log only when new events are added (not on mount/tab switch)
  useEffect(() => {
    const currentLength = events ? events.length : 0;
    if (currentLength > prevEventsLengthRef.current && eventsContainerRef.current) {
      eventsContainerRef.current.scrollTop = eventsContainerRef.current.scrollHeight;
    }
    prevEventsLengthRef.current = currentLength;
  }, [events]);

  // Calculate per-submitter statistics from individual events
  // These come from the aggregator's direct 'submission_accepted'/'submission_rejected' events
  const submitterStats = useMemo(() => {
    const stats = {};
    
    if (!events || events.length === 0) return stats;
    
    events.forEach((event) => {
      // Listen for aggregator's direct events (submission_accepted/rejected)
      if (event.event === 'submission_accepted' || event.event === 'submission_rejected') {
        const data = event.data || {};
        const submitterId = data.submitter_id;
        const isAccepted = event.event === 'submission_accepted';
        
        // Use explicit check for submitter_id to handle edge cases (0 is valid but falsy)
        if (submitterId !== undefined && submitterId !== null) {
          const key = `${submitterId}`;
          
          if (!stats[key]) {
            stats[key] = {
              submitter_id: submitterId,
              model: data.submitter_model || 'N/A',
              provider: data.submitter_provider || 'lm_studio',
              accepted: 0,
              rejected: 0,
              all_events: []
            };
          }
          
          // Update model info if available (latest event wins)
          if (data.submitter_model) {
            stats[key].model = data.submitter_model;
          }
          if (data.submitter_provider) {
            stats[key].provider = data.submitter_provider;
          }
          
          if (isAccepted) {
            stats[key].accepted++;
          } else {
            stats[key].rejected++;
          }
          
          // Store the event for this specific submitter
          stats[key].all_events.unshift({
            type: isAccepted ? 'accepted' : 'rejected',
            timestamp: event.timestamp,
            total: isAccepted ? data.total_acceptances : data.total_rejections
          });
        }
      }
    });
    
    return stats;
  }, [events]);

  const formatEventMessage = (event) => {
    const data = event.data || {};
    const proofName = formatProofName(data);
    const proofTarget = data.theorem_statement || data.theorem_id || '';
    const proofRoundLabel = () => {
      const round = Number(data.proof_round_index || 0);
      const maxRounds = Number(data.proof_max_rounds || 0);
      if (round <= 0) return '';
      if (
        data.run_mode === 'loop_with_pruning'
        || data.proof_run_unbounded === true
        || maxRounds === 0
      ) {
        return `Proof round ${round}`;
      }
      if (maxRounds <= 1) return '';
      return `Proof round ${round}/${maxRounds}`;
    };
    const proofLeanResponse = () => formatProofLeanResponse(data, {
      emptyFallback: DEFAULT_EMPTY_PROOF_FEEDBACK,
    });
    const formatProofNoveltyTier = (tier) => {
      switch (tier) {
        case 'major_mathematical_discovery':
          return 'Major mathematical discovery';
        case 'mathematical_discovery':
          return 'Mathematical discovery';
        case 'novel_variant':
          return 'Novel variant';
        case 'novel_formulation':
          return 'Novel formulation';
        case 'not_novel':
          return 'Not novel';
        case 'novel':
          return 'Novel';
        default:
          return tier ? String(tier).replace(/_/g, ' ') : 'Not rated';
      }
    };
    const proofNoveltyMessage = () => {
      const tierLabel = formatProofNoveltyTier(data.novelty_tier || (data.is_novel ? 'novel' : 'not_novel'));
      const duplicateNote = data.duplicate ? ' (duplicate proof reused)' : '';
      const rawReason = String(data.novelty_reasoning || data.reasoning || '').replace(/\s+/g, ' ').trim();
      const reason = rawReason.length > 240 ? `${rawReason.slice(0, 240)}...` : rawReason;
      const isGroup = data.novelty_scope === 'group';
      const groupSize = getNoveltyGroupSize(data);
      const scopeLabel = isGroup
        ? `finite verified group${groupSize ? ` of ${groupSize} proofs` : ''}`
        : 'accepted Lean statement alone';
      const rawGroupClaim = isGroup
        ? String(data.novelty_group_claim || '').replace(/\s+/g, ' ').trim()
        : '';
      const groupClaim = rawGroupClaim.length > 240
        ? `${rawGroupClaim.slice(0, 240)}...`
        : rawGroupClaim;
      return `${proofName} Lean 4 novelty validator rating (${scopeLabel}): ${tierLabel}${duplicateNote}${reason ? ` - ${reason}` : ''}${groupClaim ? ` Combined claim: ${groupClaim}` : ''}${proofTarget ? ` (${proofTarget})` : ''}`;
    };
    
    switch (event.event) {
      case 'auto_research_started':
        return 'Autonomous research started';
      case 'auto_research_stopped':
        return data.message || `Research stopped. Total: ${data.final_stats?.total_papers_completed || 0} papers`;
      // Topic exploration events (pre-brainstorm)
      case 'topic_exploration_started':
        return `Topic exploration started (target: ${data.target || 5} candidates${data.resumed_count ? `, resumed: ${data.resumed_count}` : ''})`;
      case 'topic_exploration_progress': {
        const question = data.latest_question ? data.latest_question.substring(0, 80) + '...' : '';
        return `Exploration candidate ${data.accepted}/${data.target} accepted${question ? `: ${question}` : ''}`;
      }
      case 'topic_exploration_rejected':
        return `Exploration candidate rejected (${data.accepted_so_far || 0}/${data.target || 5} accepted)`;
      case 'topic_exploration_complete':
        return `Topic exploration complete: ${data.accepted_count} candidates (${data.total_attempts} attempts)`;
      // Paper title exploration events
      case 'paper_title_exploration_started':
        return `Title exploration started (target: ${data.target || 5} candidate titles)`;
      case 'paper_title_exploration_progress':
        return `Title candidate ${data.accepted}/${data.target} accepted`;
      case 'paper_title_exploration_complete':
        return `Title exploration complete: ${data.accepted_count} candidates (${data.total_attempts} attempts)`;
      case 'topic_selected':
        return `Topic selected: ${data.action} - ${data.topic_prompt || data.topic_id}`;
      case 'topic_selection_rejected':
        return `Topic rejected: ${data.reasoning?.substring(0, 100)}...`;
      // Aggregator's direct per-submission events
      case 'submission_accepted': {
        const modelName = data.submitter_model ? (data.submitter_model.split('/')[1] || data.submitter_model.substring(0, 15)) : '';
        const creativityPrefix = data.creativity_emphasized ? '(Creativity Emphasized) ' : '';
        return `${creativityPrefix}Submitter ${data.submitter_id} [${modelName}]: ✓ ACCEPTED (total: ${data.total_acceptances})`;
      }
      case 'submission_rejected': {
        const modelName = data.submitter_model ? (data.submitter_model.split('/')[1] || data.submitter_model.substring(0, 15)) : '';
        const creativityPrefix = data.creativity_emphasized ? '(Creativity Emphasized) ' : '';
        const feedback = event.validatorFeedback
          || data.activity_feedback
          || data.validator_feedback
          || data.reasoning
          || '';
        return `${creativityPrefix}Submitter ${data.submitter_id} [${modelName}]: ✗ REJECTED (total: ${data.total_rejections})${feedback ? ` — Validator feedback: ${feedback}` : ''}`;
      }
      case 'completion_review_started':
        return `[${data.topic_id}] Completion review at ${data.submission_count} submissions`;
      case 'completion_review_result':
        return `[${data.topic_id}] Review decision: ${data.decision}`;
      case 'paper_writing_started':
        return `Starting paper: "${data.title}"`;
      case 'paper_section_completed':
        return `Section complete: ${data.section_type}`;
      case 'paper_completed':
        return `Paper complete: "${data.title}" (${data.word_count?.toLocaleString()} words)`;
      case 'paper_redundancy_review':
        return data.should_remove 
          ? `Redundancy: Removed ${data.paper_id}` 
          : 'Redundancy: No removal needed';
      case 'proof_framing_decided':
        return formatProofFramingDecidedMessage(data, 'run');
      case 'proof_check_started':
        if (data.trigger === 'manual') {
          return `Manual proof check started for ${data.source_type} ${data.source_id}`;
        }
        if (data.trigger === 'retry') {
          return `Paper-stage proof retry started for ${data.source_type} ${data.source_id}`;
        }
        return `${proofRoundLabel() || 'Proof check'} started for ${data.source_type} ${data.source_id}`;
      case 'proof_retry_scheduled':
        return data.message || `Scheduled ${data.count || 0} proof retry candidate(s) for paper ${data.source_id}`;
      case 'proof_retry_started':
        return data.message || `Retrying ${data.count || 0} failed proof candidate(s) against paper ${data.source_id}`;
      case 'proof_check_no_candidates':
        return formatEmptyProofDiscoveryMessage(
          proofRoundLabel() ? `${proofRoundLabel()} discovery` : 'Proof discovery',
        );
      case 'proof_check_candidates_found': {
        const count = Number(data.count || 0);
        const subject = count === 1 ? 'proof candidate' : 'proof candidates';
        const prefix = proofRoundLabel() ? `${proofRoundLabel()} discovery` : 'Proof discovery';
        return `${prefix} found ${count} ${subject}; ${count} will be attempted${masterProofCountNote(data)}`;
      }
      case 'proof_candidate_list_review_started':
        return `Validator review started for proof-list attempt ${data.list_attempt || 1} (${data.proposed_count || 0} proposed${masterProofCountNote(data, 'proposed')})`;
      case 'proof_candidate_list_review_accepted':
        return `Validator accepted proof-list attempt ${data.list_attempt || 1}: ${data.approved_count || 0}/${data.proposed_count || 0} novel candidates approved for Lean`;
      case 'proof_candidate_list_review_rejected':
        return `Validator rejected proof-list attempt ${data.list_attempt || 1}: ${data.approved_count || 0}/${data.proposed_count || 0} novel (at least one novel candidate required). Feedback: ${data.feedback || 'Regenerate more novel proof targets.'}`;
      case 'proof_candidate_list_review_interrupted':
        return data.message || `Validator proof-list review attempt ${data.list_attempt || 1} was interrupted without a semantic decision.`;
      case 'proof_candidate_list_regeneration_started':
        return `Regenerating proof candidates after Validator rejection (attempt ${data.list_attempt || 1})`;
      case 'proof_attempt_started':
        return formatProofAttemptStartedMessage(data);
      case 'proof_attempt_failed':
        return data.failure_kind === 'output_truncated' || data.lean_was_run === false
          ? `${proofName}, Attempt ${data.attempt || '?'} final: ${data.message || 'Model output truncated before usable Lean code was returned; Lean 4 was not run.'}`
          : `${proofName}, Attempt ${data.attempt || '?'} result: ${proofLeanResponse()}`;
      case 'proof_lean_accepted':
        return `${proofName}, Attempt ${data.attempt || '?'} final: ${proofLeanResponse()}`;
      case 'proof_integrity_rejected':
        return `${proofName} proof feedback: integrity check rejected this attempt — ${data.reason || proofTarget}`;
      case 'proof_verified':
        return `${proofName} verified and accepted: ${proofTarget}`;
      case 'proof_attempts_exhausted':
        return `${proofName} terminated: proof attempts exhausted for ${proofTarget}`;
      case 'proof_truncation_recovery_exhausted':
        return data.message || `${proofName} exhausted output-truncation recovery.`;
      case 'master_proof_progress':
        return formatMasterProofMessage(data);
      case 'proof_novelty_assessment_started':
        return `${proofName} novelty assessment started: ranking the mathematical result actually established by Lean-verified code.${data.verified_group_candidates_available ? ' Verified same-run group evidence is available if it establishes a stronger combined claim.' : ''}${proofTarget ? ` (${proofTarget})` : ''}`;
      case 'novel_proof_discovered':
        return proofNoveltyMessage();
      case 'known_proof_verified':
        return proofNoveltyMessage();
      case 'proof_registration_duplicate':
        return proofNoveltyMessage();
      case 'proof_check_complete': {
        return formatProofCheckCompleteText(data, {
          label: proofRoundLabel() || 'Proof check',
          detail: String(data.message || '').replace(/\s+/g, ' ').trim(),
        });
      }
      case 'proof_run_queued':
      case 'proof_run_round_started':
      case 'proof_run_round_complete':
      case 'proof_run_provider_paused':
      case 'proof_run_repair_required':
      case 'proof_run_terminal':
        return formatProofRunEventMessage(event.event, data);
      case 'proof_prune_review_queued':
        return `Proof-context prune review queued (${(data.trigger_reasons || []).join(', ') || 'proof pressure'})`;
      case 'proof_prune_review_started':
        return 'Proof-context prune review started in the background';
      case 'proof_prune_proposed':
        return `Proof-context prune proposed for ${data.proposal?.proof_id || data.proof_id || 'one occurrence'}`;
      case 'proof_prune_validation_started':
        return 'Independent proof-context prune validation started';
      case 'proof_prune_no_change':
        return `Proof-context review kept all active proofs${data.reason ? `: ${data.reason}` : ''}`;
      case 'proof_prune_rejected':
        return `Proof-context prune rejected${data.reason ? `: ${data.reason}` : ''}`;
      case 'proof_prune_stale':
        return `Proof-context prune became stale and was not applied${data.reason ? `: ${data.reason}` : ''}`;
      case 'proof_prune_applied':
        return `Proof-context prune applied to ${data.proof_id || 'one occurrence'}`;
      case 'proof_prune_provider_paused':
        return withRouteIdentity(
          data.message || 'Proof-context pruning paused for provider credits; proof solving continues',
          data,
        );
      case 'proof_prune_repair_required':
        return withRouteIdentity(
          `Proof-context pruning needs settings repair${data.message ? `: ${data.message}` : ''}`,
          data,
        );
      case 'proof_prune_error':
        return withRouteIdentity(
          data.message || 'Proof-context pruning failed without changing proof context',
          data,
        );
      case 'hung_connection_alert':
        return formatHungConnectionMessage(data);
      case MODEL_OUTPUT_NORMALIZED_EVENT:
        return formatModelOutputNormalizedMessage(data);
      case MODEL_OUTPUT_CONTRACT_FAILED_EVENT:
      case VALIDATOR_OUTPUT_CONTRACT_FAILED_EVENT:
      case 'compiler_warning':
        return formatModelOutputContractFailedMessage(data);
      case VALIDATOR_BATCH_INTERRUPTED_EVENT:
        return formatValidatorBatchInterruptedMessage(data);
      default:
        return event.message || event.event;
    }
  };

  const getEventClass = (event) => {
    const eventName = event.event || '';
    if (eventName === 'proof_check_complete' && isProofCheckErrorEvent(event.data || {})) {
      return 'log-reject';
    }
    if (
      eventName === 'proof_attempt_failed' ||
      eventName === 'proof_attempts_exhausted' ||
      eventName === 'proof_truncation_recovery_exhausted' ||
      eventName === 'proof_integrity_rejected' ||
      eventName === 'proof_prune_rejected' ||
      eventName === 'proof_prune_stale' ||
      eventName === 'proof_prune_error' ||
      eventName === 'smt_check_error'
    ) {
      return 'log-reject';
    }
    if (
      eventName === 'proof_lean_accepted' ||
      eventName === 'proof_verified' ||
      eventName === 'novel_proof_discovered' ||
      eventName === 'known_proof_verified' ||
      eventName === 'proof_registration_duplicate' ||
      eventName === 'proof_check_complete' ||
      eventName === 'proof_prune_no_change' ||
      eventName === 'proof_prune_applied'
    ) {
      return 'log-success';
    }
    if (
      eventName === 'hung_connection_alert'
      || eventName === 'proof_prune_provider_paused'
      || eventName === 'proof_prune_repair_required'
      || eventName === MODEL_OUTPUT_CONTRACT_FAILED_EVENT
      || eventName === VALIDATOR_OUTPUT_CONTRACT_FAILED_EVENT
      || eventName === VALIDATOR_BATCH_INTERRUPTED_EVENT
      || eventName === 'compiler_warning'
      || (eventName === 'proof_framing_decided' && event.data?.unresolved)
    ) {
      return 'log-warning';
    }
    if (
      eventName === MODEL_OUTPUT_NORMALIZED_EVENT ||
      eventName === 'proof_framing_decided' ||
      eventName === 'proof_check_started' ||
      eventName === 'proof_novelty_assessment_started' ||
      eventName === 'proof_retry_scheduled' ||
      eventName === 'proof_retry_started' ||
      eventName === 'proof_check_no_candidates' ||
      eventName === 'proof_candidate_list_review_started' ||
      eventName === 'proof_candidate_list_review_interrupted' ||
      eventName === 'proof_candidate_list_regeneration_started' ||
      eventName === 'proof_check_candidates_found' ||
      eventName === 'proof_attempt_started'
    ) {
      return 'log-info';
    }
    if (eventName.includes('completed') || eventName.includes('accepted') || eventName === 'submission_accepted' || eventName === 'topic_exploration_complete' || eventName === 'paper_title_exploration_complete') {
      return 'log-success';
    }
    if (eventName.includes('rejected') || eventName === 'submission_rejected' || eventName === 'topic_exploration_rejected') {
      return 'log-reject';
    }
    if (eventName.includes('started') || eventName.includes('review') || eventName.includes('progress')) {
      return 'log-info';
    }
    return '';
  };

  const toggleSubmitterExpanded = (submitterId) => {
    setExpandedSubmitters(prev => ({
      ...prev,
      [submitterId]: !prev[submitterId]
    }));
  };

  return (
    <div className="autonomous-logs">
      <ProofCompetitionBenchmarkReport current />
      {/* Metrics Grid */}
      <div className="logs-metrics">
        <div className="metric-card">
          <span className="metric-value">{stats?.total_brainstorms_created || 0}</span>
          <span className="metric-label">Brainstorms</span>
        </div>
        
        <div className="metric-card">
          <span className="metric-value">{stats?.total_brainstorms_completed || 0}</span>
          <span className="metric-label">Completed</span>
        </div>
        
        <div className="metric-card">
          <span className="metric-value">{stats?.total_papers_completed || 0}</span>
          <span className="metric-label">Papers</span>
        </div>
        
        <div className="metric-card">
          <span className="metric-value">{stats?.total_papers_pruned || stats?.total_papers_archived || 0}</span>
          <span className="metric-label">Pruned</span>
        </div>
        
        <div className="metric-card">
          <span className="metric-value">{stats?.total_submissions_accepted || 0}</span>
          <span className="metric-label">Accepted</span>
        </div>
        
        <div className="metric-card">
          <span className="metric-value">{stats?.total_submissions_rejected || 0}</span>
          <span className="metric-label">Rejected</span>
        </div>
        
        <div className="metric-card">
          <span className="metric-value">
            {((stats?.acceptance_rate || 0) * 100).toFixed(1)}%
          </span>
          <span className="metric-label">Accept Rate</span>
        </div>
        
        <div className="metric-card">
          <span className="metric-value">{stats?.completion_reviews_run || 0}</span>
          <span className="metric-label">Reviews</span>
        </div>
        
        <div className="metric-card">
          <span className="metric-value">{stats?.topic_selection_rejections || 0}</span>
          <span className="metric-label">Topic Rejects</span>
        </div>
        
        <div className="metric-card">
          <span className="metric-value">{stats?.paper_redundancy_reviews_run || 0}</span>
          <span className="metric-label">Redundancy</span>
        </div>
      </div>

      {/* Per-Submitter Statistics */}
      <h4 style={{ marginTop: '20px' }}>Per-Submitter Statistics</h4>
      <div className="submitter-stats-container">
        {Object.keys(submitterStats).length === 0 ? (
          <div className="auto-empty-state">
            No submission data yet.
          </div>
        ) : (
          Object.values(submitterStats)
            .sort((a, b) => parseInt(a.submitter_id) - parseInt(b.submitter_id))
            .map((submitter) => {
              const total = submitter.accepted + submitter.rejected;
              const acceptRate = total > 0 ? ((submitter.accepted / total) * 100).toFixed(1) : 0;
              const isExpanded = expandedSubmitters[submitter.submitter_id];
              
              return (
                <div 
                  key={submitter.submitter_id} 
                  className="submitter-stat-card"
                >
                  <div 
                    className="submitter-header"
                    onClick={() => toggleSubmitterExpanded(submitter.submitter_id)}
                    style={{ cursor: 'pointer' }}
                  >
                    <span className="submitter-title">
                      Submitter {submitter.submitter_id}
                      {submitter.submitter_id === '1' && ' (Main)'}
                      {isExpanded ? ' ▼' : ' ▶'}
                    </span>
                    <span className="submitter-model">
                      {submitter.model ? (submitter.model.split('/')[1] || submitter.model.substring(0, 15)) : 'N/A'}
                    </span>
                  </div>
                  
                  <div className="submitter-stats-line">
                    <span className="stat-item success">
                      ✓ {submitter.accepted} Accepted
                    </span>
                    <span className="stat-item reject">
                      ✗ {submitter.rejected} Rejected
                    </span>
                    <span className="stat-item info">
                      {acceptRate}% Rate
                    </span>
                  </div>

                  {/* Expanded Details - Show ALL events for this submitter */}
                  {isExpanded && (
                    <div className="submitter-expanded">
                      <div className="detail-section">
                        <strong>Model Details:</strong>
                        <div className="detail-item">
                          <span>Model:</span> {submitter.model}
                        </div>
                        <div className="detail-item">
                          <span>Provider:</span> {submitter.provider}
                        </div>
                      </div>
                      
                      <div className="detail-section">
                        <strong>Event Log for Submitter {submitter.submitter_id}:</strong>
                        {submitter.all_events.length === 0 ? (
                          <div style={{ fontSize: '0.9em', color: '#999' }}>No events</div>
                        ) : (
                          <div className="recent-events-list">
                            {submitter.all_events.map((evt, idx) => (
                              <div key={idx} className={`recent-event ${evt.type}`}>
                                <span className="event-type">
                                  {evt.type === 'accepted' ? '✓' : '✗'}
                                </span>
                                <span className="event-count">#{evt.total}</span>
                                <span className="event-time">
                                  {new Date(evt.timestamp).toLocaleTimeString()}
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              );
            })
        )}
      </div>

      <ApiCallLogs
        api={autonomousAPI}
        workflow="autonomous"
        style={{ marginTop: '30px' }}
      />

      {/* Event Log */}
      <h4 style={{ marginTop: '20px' }}>Event Log</h4>
      <div className="logs-events" ref={eventsContainerRef}>
        {(!events || events.length === 0) ? (
          <div className="auto-empty-state">
            No events recorded yet.
          </div>
        ) : (
          events.map((event, index) => (
            <div 
              key={index} 
              className={`auto-log-entry ${getEventClass(event)}`}
            >
              <span className="log-time">
                {new Date(event.timestamp).toLocaleTimeString()}
              </span>
              <span className="log-event">
                {event.event.replace(/_/g, ' ')}
              </span>
              <span className="log-message">
                {withProofModel(formatEventMessage(event), event.data || {}, event.type || event.event || '')}
              </span>
            </div>
          ))
        )}
      </div>
    </div>
  );
};

export default AutonomousResearchLogs;

