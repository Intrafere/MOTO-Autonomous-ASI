import packageInfo from '../../package.json';

export const BUNDLED_VERSION = packageInfo.version;
export const MOTO_GITHUB_URL = 'https://github.com/Intrafere/MOTO-Autonomous-ASI';
export const releaseNotes = {
  '1.1.15': {
    summary: 'A new Save & Restart button brings MOTO back exactly where it was, MOTO now checks whether the hypotheses of a conditional theorem can actually hold, proof checks pick up where they left off, and older research can be sent back to Lean 4 from the Completed Works Library.',
    sections: [
      {
        title: 'Save & Restart',
        tone: 'feature',
        intro: 'Restart MOTO without losing your place.',
        items: [
          'A new **Save & Restart** button sits at the top right, beside the version button. It restarts MOTO\'s backend and continues whatever was running from its saved progress: the Aggregator, Single Paper Writer, Autonomous Research (with the 24/7 Director or a direct answer), or the Proof Solver.',
          'Every running proof check, one round or a continuous loop, starts again on the same source with the same models and limits and keeps counting its rounds. Model calls that were still running are sent again.',
          'Before anything happens, a confirmation lists exactly what will resume. The page then waits while MOTO comes back and reloads by itself, or lists anything that could not resume.',
          'A runtime limit keeps the time it had left, and the 24/7 Director continues even when "Resume after MOTO restarts" is off.',
          'Agents and scripts can do the same with moto restart --yes (moto restart --dry-run only shows what would resume). Save & Restart needs a MOTO opened by its launcher; plain restarts and crashes behave as before.',
        ],
      },
      {
        title: 'Conditional theorems are checked',
        tone: 'feature',
        intro: 'A proof of "if these assumptions hold, then the result follows" only helps if the assumptions can hold where the problem is still open.',
        items: [
          'Proof discovery now has to explain why a conditional theorem\'s assumptions can hold, and the Validator rejects candidates whose assumptions contradict each other, only cover a case that is already solved, or come with no credible reason, before any proof attempts are spent.',
          'After Lean accepts a proof, MOTO runs a quick **Lean hypothesis check** that tries to prove the assumptions contradictory, and the novelty review says whether they are unconditional, shown to hold, unverified, already solved, or contradictory.',
          'A proof with contradictory or already-solved assumptions is still saved but rated **not novel**, and no longer counts toward group novelty ratings. Impossibility results are never downgraded. When the review (not Lean) reached that verdict on a brainstorm, proving the assumptions fail becomes an open target for later rounds.',
          'Proof cards in Mathematical Proofs and the Proof Library show the hypothesis status with its reason, and later prompts mark conditional proofs whose assumptions were not shown to hold. The Proof Solver views do not show it yet.',
          'Proof discovery, brainstorm Lean proofs, and Single Paper Writer rigor now prefer the unconditional version of a result when it is within reach.',
        ],
      },
      {
        title: 'Send older research back to Lean 4',
        tone: 'feature',
        items: [
          'A new **Stage 1 Brainstorm History** tab in the Completed Works Library lists the brainstorms of every research run, grouped by run, each with the same "Try to prove with Lean 4 theorem prover" button, run status, and Stop control as in the current run.',
          'In the **Proof Library**, each research run\'s collection now has its own Lean 4 button. It works only from that run\'s verified proofs in the list you are viewing (Novel, Duplicate Novel, Not Novel, or All) and stores new proofs in that run\'s collection.',
        ],
      },
      {
        title: 'Proof checks pick up where they left off',
        tone: 'feature',
        items: [
          'Master proofs still being built when you stop a check keep every step they closed. The next "Try to prove with Lean 4 theorem prover" on the same brainstorm or paper continues them in its first round, and a looping check looks for new proofs after that.',
          'The model running the new check does the continuing, so one model can finish a proof another one started.',
          'To start fresh instead, tick **Restart proof loop** in the proof check popup\'s Advanced section. The saved files of the closed master proofs are kept.',
        ],
      },
      {
        title: 'Choose which model selects proofs',
        tone: 'feature',
        items: [
          'One model can now choose which proofs to attempt while another solves them. Set it for one run in the proof check popup\'s Advanced section, or save one under the Rigor & Proofs Submitter in Autonomous Settings.',
          'The Rigor & Proofs model, or the proof model chosen for the run, still writes every Lean proof, and the Validator still reviews every proposed list. When it is off, nothing changes.',
        ],
      },
      {
        title: 'Changes',
        items: [
          'Proofs that take a shortcut are now caught during the attempt, and the model gets to fix them. native_decide, decide +native, and #exit are spotted before Lean runs, and the axiom check happens right after each accepted attempt. Before, a proof rejected by the axiom check ended its theorem with no further attempts.',
          'The recommended Autonomous and Proof Solver profiles now use OpenRouter\'s always-latest model names where one exists (Gemini Pro, DeepSeek Pro, GPT Sol, Grok), and point at **MiniMax M4** and **GPT-6.2 Sol Pro** otherwise. A one-time update moves saved settings off the replaced models; models you pick afterwards are never changed.',
          'When a model uses up its whole output limit while still thinking, MOTO now resends the request on every provider with a note asking it to reach its answer sooner, shown in Live Activity. Press Stop to end the resends.',
        ],
      },
      {
        title: 'Fixes',
        items: [
          '**Save chat logs** now stays on until you turn it off.',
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
