import {
  buildDirectorStartFields,
  settingsToAutonomousConfig,
} from './autonomousProfiles';
import { formatDirectorDecisionLabel, formatDirectorEventMessage } from './activityStyles';

describe('Autonomous start request Director fields', () => {
  test('saved Director settings reach the start request as seconds when the checkbox is on', () => {
    const config = settingsToAutonomousConfig({
      directorEnabled: true,
      directorNoProgressHours: 1.5,
    });
    expect(buildDirectorStartFields(config)).toEqual({
      autonomous_director_enabled: true,
      director_no_progress_seconds: 5400,
      director_resume_on_restart: false,
    });
  });

  test('the Director is off when the checkbox is off, with the default no-progress time', () => {
    const config = settingsToAutonomousConfig({ directorEnabled: false });
    expect(buildDirectorStartFields(config)).toEqual({
      autonomous_director_enabled: false,
      director_no_progress_seconds: 3 * 3600,
      director_resume_on_restart: false,
    });
  });

  test('resume after restart is off by default and sent only when the user turned it on', () => {
    expect(settingsToAutonomousConfig({}).director_resume_on_restart).toBe(false);
    const config = settingsToAutonomousConfig({ directorEnabled: true, directorResumeOnRestart: true });
    expect(buildDirectorStartFields(config).director_resume_on_restart).toBe(true);
  });

  test('hosted mode and builds without the Director always send it off', () => {
    const config = settingsToAutonomousConfig({ directorEnabled: true });
    expect(buildDirectorStartFields(config, { genericMode: true }).autonomous_director_enabled).toBe(false);
    expect(buildDirectorStartFields(config, { directorAvailable: false }).autonomous_director_enabled).toBe(false);
    expect(buildDirectorStartFields(config, { directorAvailable: undefined }).autonomous_director_enabled).toBe(true);
  });

  test('out-of-range saved hours are clamped to the backend limits', () => {
    const fields = buildDirectorStartFields({
      autonomous_director_enabled: true,
      director_no_progress_hours: 0.1,
    });
    expect(fields).not.toHaveProperty('director_review_interval_seconds');
    expect(fields.director_no_progress_seconds).toBe(1800);
  });
});

describe('Director WebSocket activity formatting', () => {
  test('formats a goal-solved event', () => {
    expect(formatDirectorEventMessage('director_goal_solved', { episode: 4 }))
      .toBe('Director: research goal solved and verified');
  });

  test('formats a decision event with its label and assessment', () => {
    expect(formatDirectorEventMessage('director_decision', {
      decision: 'rescope_prompt',
      progress_assessment: 'The bound needs a new approach.',
      route_changes: [{ role: 'validator' }, { role: 'writer' }],
    })).toBe('Director review: narrow the focus and start a new episode (2 model changes) - The bound needs a new approach.');
    expect(formatDirectorEventMessage('director_decision', {})).toBe('Director review: no change');
  });

  test('decision labels are plain and fall back to readable text', () => {
    expect(formatDirectorDecisionLabel('candidate_solved')).toBe('check whether the goal is solved');
    expect(formatDirectorDecisionLabel('wait_for_repair')).toBe('wait for a provider or setup fix');
    expect(formatDirectorDecisionLabel('some_future_choice')).toBe('some future choice');
    expect(formatDirectorDecisionLabel(undefined)).toBe('');
  });
});
