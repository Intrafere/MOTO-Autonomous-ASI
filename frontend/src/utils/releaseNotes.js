import packageInfo from '../../package.json';

export const BUNDLED_VERSION = packageInfo.version;
export const MOTO_GITHUB_URL = 'https://github.com/Intrafere/MOTO-Autonomous-ASI';
export const releaseNotes = {
  '1.1.16': {
    holidayYear: 2027,
    summary: 'Wolfram Alpha now helps every solving mode, repeated prompt text costs less with more providers, the Progressive Solution Path is there from the start of a run, and translations read better.',
    sections: [
      {
        title: 'Wolfram Alpha in every solving mode',
        tone: 'feature',
        intro: 'Models can now check their calculations while they solve, not only while they write a paper.',
        items: [
          'Brainstorming, Lean 4 proof work, the Proof Solver, direct answers, and the 24/7 Director can each use up to **20 Wolfram Alpha queries per answer**.',
          'A result only guides the work. Every proof must still pass Lean 4.',
          'To use it, add your Wolfram Alpha App ID under Agent Tools and turn it on. Live Activity shows how many calculations an answer checked.',
        ],
      },
      {
        title: 'Lower cost for repeated prompts',
        tone: 'feature',
        items: [
          '**Prompt caching** now works with every provider that supports it, so text MOTO sends again and again costs less and starts faster. There is nothing to set up.',
          'Replaying 18,857 past MOTO calls gives an estimated **25% lower input cost**. Your savings depend on your models and providers.',
        ],
      },
      {
        title: 'A stronger Progressive Solution Path',
        tone: 'feature',
        items: [
          'The path now exists **from the start of a run**, instead of appearing after five accepted ideas.',
          'Steps can cite the work behind them, such as verified proofs, papers, and accepted ideas (what can be cited depends on the mode). MOTO checks each citation itself and shows labels such as "Lean-verified".',
          'The 24/7 Director now sees the path, can propose changes to it, and carries it into each new episode. Validators can also propose clearing a path that no longer helps.',
        ],
      },
      {
        title: 'Better translations',
        tone: 'feature',
        items: [
          'Auto Top-p Translate now sees the whole document, chooses which part to work on, and can go back to improve earlier parts.',
          'A document is finished once every paragraph has been confirmed three times. This uses about **2 to 4 times as many model calls** as before. Translations already in progress are kept.',
        ],
      },
      {
        title: 'Changes',
        items: [
          'Brainstorm ideas are no longer rejected automatically for wording such as "this contradicts Lemma 2". The Validator model now judges them.',
          'The Validator can now keep a Lean-verified proof out of a brainstorm when it does not help. The proof is still saved in your proof database.',
        ],
      },
      {
        title: 'Fixes',
        items: [
          '**Final answers** now wait and resume, or tell you what to repair, after a provider or Lean setup problem. Before, the final answer could be dropped.',
          'New papers store their full abstract instead of the first 500 characters, and a final answer no longer gets another paper\'s abstract.',
          'Brainstorms now receive the feedback from their completion reviews.',
          'Stopping MOTO during a proof\'s novelty review no longer loses the proof\'s record.',
          'A Lean file that proves nothing is no longer stored as a verified proof.',
        ],
      },
    ],
    closing: 'Happy Holidays from everyone at Intrafere, and stay tuned for SyntheticLib\'s imminent launch!',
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
