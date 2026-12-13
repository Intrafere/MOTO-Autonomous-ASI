import packageInfo from '../../package.json';

export const BUNDLED_VERSION = packageInfo.version;
export const MOTO_GITHUB_URL = 'https://github.com/Intrafere/MOTO-Autonomous-ASI';
export const releaseNotes = {
  '1.1.14': {
    summary: 'Verified proofs now pass a Lean axiom audit, Supercharge becomes a step-by-step brainstorm with a set Acceptance Depth, proof checks gain per-run model choices and run side by side with Autonomous Research, same-model roles run in parallel on every provider except a single LM Studio copy, and LeanOJ, master proofs, and translation get a round of fixes.',
    sections: [
      {
        title: 'Stronger proof checking',
        tone: 'feature',
        intro: 'Lean accepting a proof is no longer the last word.',
        items: [
          'After Lean accepts a complete proof, MOTO now runs a **kernel axiom audit**: it asks Lean which axioms the proof depends on and rejects it if it uses anything beyond propext, Classical.choice, and Quot.sound.',
          'This catches added assumptions the source scan cannot see, native_decide, and files that end early with #exit. It covers Autonomous and manual proof checks, compiler rigor, brainstorm proofs, master proofs, and LeanOJ final solutions (a LeanOJ template\'s own axioms stay allowed).',
          'Each accepted proof is now checked by Lean twice, so storing it takes a little longer. If the audit itself cannot run, the Lean-accepted proof is kept.',
          'SMT tactic hints now suggest decide instead of nativeDecide.',
        ],
      },
      {
        title: 'Supercharge, one step at a time',
        tone: 'feature',
        items: [
          'Supercharge now works like a MOTO brainstorm instead of merging four answers written at once. The role answers, the workflow\'s **Validator** accepts or rejects it with feedback, and the role then tries to improve on its accepted answer or asks to keep it (the Validator reviews keep requests too).',
          'Checking Supercharge shows an **Acceptance Depth** box: how many accepted answers the role needs, 3 by default. A Supercharged role uses at least that many calls plus as many Validator calls, and more when answers are rejected.',
          'The role sees its five most recent rejected attempts with the Validator\'s feedback, oldest left out first when the prompt is full.',
        ],
      },
      {
        title: 'More control over proof checks',
        items: [
          'The proof check menu has a new **Advanced** section. You can pick a different **proof model** or **Validator model** for that run only, starting from your current choice; your saved settings do not change.',
          '**Stop after this many empty rounds in a row** sets when a loop run ends on its own (10 by default; 0 runs until you press Stop). The moto CLI gets the same limit with --empty-rounds N.',
          'Proof checks on the same brainstorm or paper now **run side by side**. Autonomous Research no longer pauses while your own check runs on the source it has reached. If two checks pick the same master proof, they take turns on its saved scaffold and Live Activity shows the wait.',
          '**Concurrent Proof Attempts** can now be changed while a run is active, under Allowed Outputs or in Advanced Settings. The new number applies from the next proof round.',
        ],
      },
      {
        title: 'More work at once',
        items: [
          'When every Aggregator role uses the **same model on vLLM, OpenRouter, or another cloud provider**, the submitters now run in parallel. Only a single local LM Studio model with one loaded copy still runs one call at a time.',
          'OpenRouter calls for one model are no longer limited to 3 at once; rate limits are handled by the usual retry and cooldown waits.',
          'vLLM calls are spread over every listed server that serves the model, going to the least busy one; a server that fails is skipped for 30 seconds.',
          'LM Studio with several loaded copies of a model sends extra calls to the least busy copy instead of queuing them all on the first.',
          'Auto Top-p Translate with batch translation on starts every waiting translation at once when both its translator and validator use vLLM.',
        ],
      },
      {
        title: 'LeanOJ',
        items: [
          'A validator\'s rejection of a Lean-verified brainstorm submission is now kept: the proof is still saved but no longer enters accepted memory or counts toward phase limits.',
          'The final proof solver\'s recent-feedback window now shows only its own latest final attempts.',
          'Topic generation no longer hangs when the validator returns an unusable reply while the topic queue is full; such replies are retried instead of recorded as rejections.',
        ],
      },
      {
        title: 'Other fixes',
        items: [
          'Master proof steps answered with the **whole Lean file** (as Leanstral does) are no longer rejected before Lean runs; MOTO leaves out the unchanged scaffold copies and checks only the new proof.',
          'Two proof checks writing at the same time can no longer lose a proof.',
          'Auto Top-p Translate no longer rejects correct translations that open with an ordinal number, such as German "3. Oktober".',
          'Autonomous Research now counts every accepted brainstorm submission, including ones later removed by cleanup, toward the 30-acceptance limit and the every-10 completion review, also after a resume.',
          'An Autonomous topic, completion-review, or Tier 3 validation prompt that is too large now stops with the context-overflow message instead of counting as a rejection.',
          'Aggregator cleanup review no longer shows proofs pruned from the run\'s context.',
          'The connectivity panel answers immediately, refreshing proof index, LM Studio, and vLLM status in the background.',
          'Boost Next keeps a reasoning-effort step-down on the Boost route and uses one boost count per answer.',
        ],
      },
      {
        title: 'Highlighted models',
        items: [
          '**Goedel-Prover-V3 27B** joins the Highlighted Models leaderboard in third place: an open-source model that is strong at proofs for its small size. Kimi K3 leaves the leaderboard; Kimi stays in the main model list.',
        ],
      },
    ],
    closing: 'Stay tuned for SyntheticLib\'s imminent launch!',
  },
};

export function releaseSeenKey(version) {
  return `moto_whats_new_seen:${version}`;
}

export function hasSeenRelease(version) {
  try {
    return localStorage.getItem(releaseSeenKey(version)) === 'true';
  } catch {
    return false;
  }
}

export function markReleaseSeen(version) {
  try {
    localStorage.setItem(releaseSeenKey(version), 'true');
  } catch {
    // Storage restrictions must never block startup or closing the dialog.
  }
}
