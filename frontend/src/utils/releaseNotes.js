import packageInfo from '../../package.json';

export const BUNDLED_VERSION = packageInfo.version;
export const MOTO_GITHUB_URL = 'https://github.com/Intrafere/MOTO-Autonomous-ASI';
export const releaseNotes = {
  '1.1.13': {
    summary: 'Every role gets its own temperature, Auto reasoning effort now means the maximum on every provider and steps down instead of failing, proof competition benchmarks become charts, and proof models, master proofs, and the launcher get a round of fixes.',
    sections: [
      {
        title: 'A temperature for every role',
        tone: 'feature',
        items: [
          'Each role card now ends with a collapsed **Advanced** section holding the role\'s **reasoning effort** (moved there from the card) and a new **Temperature** control. Boost has its own temperature too.',
          'Temperature starts at **Default**, which sends nothing so the model uses its own default. A custom value from 0 to 2 is sent as set.',
          'MOTO used to send a fixed temperature of 0 to most roles. Now only extra copies of the same model running side by side, and Supercharge candidates 2 to 4, are spread a little around the role\'s temperature so their answers differ.',
          'Providers that do not accept a temperature (Codex, Kimi Code, Claude, and some OpenRouter models) grey the control out and say why.',
        ],
      },
      {
        title: 'Direct solutions first',
        items: [
          'MOTO now tries to **solve your problem directly** before trying to show it cannot be solved. Impossibility arguments and counterexamples come second, only once no direct solution still looks possible.',
        ],
      },
      {
        title: 'Auto reasoning effort',
        items: [
          '**Auto** now sends the highest effort the model supports on every provider. Claude, Amazon Bedrock, and Kimi Code used to leave it to the provider\'s default; this uses more tokens there, so pick a lower effort in a role\'s Advanced section to reduce it.',
          'When a model spends its whole output allowance thinking and returns no answer, Auto now **resends at the next lower effort** until an answer arrives, and Live Activity shows each step. An effort you chose yourself is never lowered.',
        ],
      },
      {
        title: 'Proof competition benchmarks',
        items: [
          'The **Benchmarks** tab now shows charts: problems a backup model solved that the main model did not, how each problem ended, results per model, a head-to-head view, and a table of every outcome.',
          'Each solve now records whether it proved the **intended statement** or a different one, its novelty rating, and the calls and tokens each model used.',
          'Each model\'s results name the problems it was given and a 95% range, so the tab no longer reads as a model ranking.',
        ],
      },
      {
        title: 'Proof model competition fixes',
        items: [
          'The primary proof model can be changed again; its card now edits the Rigor & Proofs Submitter directly.',
          'Secondary proof models now also run on **Search For More Mathematical Proofs** checks you start on Autonomous brainstorms and papers.',
          'Live Activity now shows a secondary model\'s attempts and names the model on every attempt line.',
          'A proof that Lean accepts but the integrity check rejects is now counted as a loss, not a win.',
        ],
      },
      {
        title: 'Master proofs',
        items: [
          'Master proofs no longer go in circles: a split whose new step restates its own goal, an earlier step, or the main theorem now counts as a failed attempt.',
          'Steps no longer fail over and over with "Unknown identifier": an attempt that uses a lemma from further down the file is turned away before Lean runs, with an explanation.',
        ],
      },
      {
        title: 'Launcher and updates',
        items: [
          'The launcher no longer closes a backend that is still starting on a slow or busy computer. It waits up to 5 minutes while the backend is working and shows how long it has waited.',
          'The updater no longer refuses to update because it mistakes an unrelated program for an open MOTO window.',
        ],
      },
      {
        title: 'Other fixes',
        items: [
          'Single Paper Writer can save or clear a paper, and show its critiques, right after MOTO starts.',
          'Opening MOTO in a new tab during a proof check now fills in the Live Activity the tab missed.',
          'Local reasoning models that write their thinking into the answer (for example Qwen3, DeepSeek-R1, and QwQ) are now read correctly, and their thinking is never fed back into later prompts.',
          'A malformed proof link now says the proof was not found instead of showing a server error.',
        ],
      },
      {
        title: 'Highlighted models',
        items: [
          '**GPT 6.2 Sol** is the new King of the Hill in the Highlighted Models list, taking over from GPT 6.1 Sol.',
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
